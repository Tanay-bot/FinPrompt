#!/usr/bin/env python3
"""Download the pinned FOMC communication dataset into gitignored `data/`.

Contract: docs/DESIGN.md §2 (pinned revision) and §10 (checksum, no silent drift).
The dataset is public (CC-BY-NC-4.0) and is never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks.fomc import (  # noqa: E402
    DATASET_REPO,
    DATASET_REVISION,
    EXPECTED_LABEL_COUNTS,
    FomcTask,
)

URL_TEMPLATE = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{{revision}}/{{name}}"
SPLIT_FILES = ("test.csv", "train.csv")
USER_AGENT = "finprompt-downloader/1.0 (+https://github.com/Tanay-bot/FinPrompt)"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise RuntimeError(f"HTTP {status} for {url}")
        return resp.read()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def verify(out_dir: Path, revision: str) -> dict[str, dict[str, object]]:
    task = FomcTask(out_dir)
    summary: dict[str, dict[str, object]] = {}
    for split in ("test", "train"):
        examples = task.load_split(split, revision)
        counts = Counter(e.label for e in examples)
        expected_n = sum(EXPECTED_LABEL_COUNTS[split].values())
        expected_counts = EXPECTED_LABEL_COUNTS[split]
        problems: list[str] = []
        if len(examples) != expected_n:
            problems.append(f"n={len(examples)} != expected {expected_n}")
        if dict(counts) != expected_counts:
            problems.append(f"label counts {dict(counts)} != expected {expected_counts}")
        ids = [e.example_id for e in examples]
        if len(set(ids)) != len(ids):
            problems.append("duplicate example IDs")
        if problems:
            raise SystemExit(f"verification failed for split {split!r}: " + "; ".join(problems))
        summary[split] = {
            "n": len(examples),
            "counts": {task.labels[k]: v for k, v in sorted(counts.items())},
            "unique_ids": len(set(ids)),
            "unique_texts": len({e.text for e in examples}),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the pinned FOMC dataset split files.")
    parser.add_argument("--revision", default=DATASET_REVISION, help="HF dataset revision (must equal the pinned SHA)")
    parser.add_argument("--out", default=str(ROOT / "data" / "fomc_communication"), help="output directory (gitignored)")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    parser.add_argument("--allow-unpinned", action="store_true", help="allow a revision other than the pinned SHA (do not use for runs)")
    args = parser.parse_args(argv)

    revision = args.revision
    if revision != DATASET_REVISION and not args.allow_unpinned:
        parser.error(
            f"revision {revision!r} is not the pinned revision {DATASET_REVISION!r}; "
            "pass --allow-unpinned only for diagnostics"
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "download_manifest.json"
    existing: dict[str, dict[str, object]] = {}
    if manifest_path.is_file():
        try:
            existing = (json.loads(manifest_path.read_text(encoding="utf-8")).get("files") or {})
        except json.JSONDecodeError:
            existing = {}

    files: dict[str, dict[str, object]] = {}
    for name in SPLIT_FILES:
        path = out_dir / name
        reuse = False
        if path.is_file() and not args.force:
            entry = existing.get(name) or {}
            if entry.get("sha256") and sha256_path(path) == entry.get("sha256") and revision == DATASET_REVISION:
                reuse = True
                files[name] = {"sha256": entry["sha256"], "bytes": path.stat().st_size}
        if reuse:
            print(f"cached  {name}: {files[name]['sha256']} ({files[name]['bytes']} bytes)")
            continue
        url = URL_TEMPLATE.format(revision=revision, name=name)
        print(f"fetch   {url}")
        try:
            data = fetch(url)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            print(f"ERROR downloading {name}: {exc}", file=sys.stderr)
            return 1
        if not data:
            print(f"ERROR downloading {name}: empty response", file=sys.stderr)
            return 1
        write_atomic(path, data)
        digest = sha256_bytes(data)
        files[name] = {"sha256": digest, "bytes": len(data)}
        print(f"wrote   {name}: {digest} ({len(data)} bytes)")

    manifest = {
        "repo": DATASET_REPO,
        "revision": revision,
        "files": files,
        "url_template": URL_TEMPLATE,
        "downloaded_utc": utc_now(),
    }
    write_atomic(manifest_path, (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8"))

    summary = verify(out_dir, revision)
    for split, info in summary.items():
        print(f"{split}: n={info['n']} counts={info['counts']} unique_ids={info['unique_ids']} unique_texts={info['unique_texts']}")
    print("sha256:")
    for name in SPLIT_FILES:
        print(f"  {name}: {files[name]['sha256']}")
    print(f"data dir is gitignored; check `git status --short` shows no data files. manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
