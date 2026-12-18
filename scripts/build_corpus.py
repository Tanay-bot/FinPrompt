#!/usr/bin/env python3
"""Fetch and parse the 1,327-document Federal Reserve corpus for Part B.

Contract: docs/DESIGN.md §4.7, §5; planning artifact 04 §3–§4.
Outputs stay in gitignored `cache/`: raw bytes in `cache/raw_fed/` and parsed
units in `cache/parsed/`. Parsing is deterministic and resumable; failures are
listed, never silently dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribute.fetch_sources import (  # noqa: E402
    MASTER_SPECS,
    RawDoc,
    ensure_master_files,
    fetch_sources,
    load_fetch_manifest,
    load_master_documents,
    sha256_bytes,
    sha256_path,
    utc_now,
    write_atomic,
)
from attribute.parse_fed import (  # noqa: E402
    PARSER_VER,
    ParseError,
    load_parser_config,
    parse_bytes,
    units_to_jsonl,
)


def _field(rec: Any, name: str, default: Any = None) -> Any:
    if isinstance(rec, dict):
        return rec.get(name, default)
    return getattr(rec, name, default)


def _canonical_cfg_sha(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_existing_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    entries: dict[str, dict[str, Any]] = {}
    for item in data.get("docs", []):
        if isinstance(item, dict) and item.get("doc_id"):
            entries[str(item["doc_id"])] = item
    return entries


def parse_corpus(
    records: Sequence[RawDoc | dict[str, Any]],
    parsed_dir: str | Path,
    parser_cfg: dict[str, Any] | None = None,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse fetched records into per-document JSONL unit files + manifest."""
    cfg = parser_cfg or {}
    parser_ver = str(cfg.get("parser_ver") or PARSER_VER)
    out = Path(parsed_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    existing = _load_existing_manifest(manifest_path)

    entries: dict[str, dict[str, Any]] = {}
    fetch_counts = {"ok": 0, "cached": 0, "failed": 0, "other": 0}
    fetch_failures: list[dict[str, Any]] = []
    parse_failures: list[dict[str, Any]] = []
    per_type: dict[str, dict[str, int]] = {}
    parsed_now = 0
    parse_cached = 0
    units_total = 0
    units_sentence = 0
    units_clause = 0

    def _type_stats(doc_type: str) -> dict[str, int]:
        if doc_type not in per_type:
            per_type[doc_type] = {"docs": 0, "parsed": 0, "parse_failed": 0, "units": 0}
        return per_type[doc_type]

    for processed, rec in enumerate(records, start=1):
        doc_id = str(_field(rec, "doc_id"))
        doc_type = str(_field(rec, "doc_type") or "unknown")
        doc_year = _field(rec, "doc_year")
        url = str(_field(rec, "url") or "")
        status = str(_field(rec, "status") or "pending")
        stats = _type_stats(doc_type)
        stats["docs"] += 1

        if status not in ("ok", "cached"):
            fetch_counts["failed" if status == "failed" else "other"] += 1
            fetch_failures.append(
                {"doc_id": doc_id, "url": url, "status": status, "error": _field(rec, "error") or status}
            )
            stats["parse_failed"] += 0
            continue
        fetch_counts[status] += 1
        raw_path = _field(rec, "path")
        if not raw_path or not Path(str(raw_path)).is_file():
            parse_failures.append({"doc_id": doc_id, "url": url, "error": f"raw file missing: {raw_path!r}"})
            stats["parse_failed"] += 1
            existing.pop(doc_id, None)
            continue
        raw_bytes = Path(str(raw_path)).read_bytes()
        raw_sha = sha256_bytes(raw_bytes)
        jsonl_path = out / f"{doc_id}.jsonl"
        prior = existing.get(doc_id)
        if (
            prior
            and prior.get("parser_ver") == parser_ver
            and prior.get("raw_sha256") == raw_sha
            and jsonl_path.is_file()
            and sha256_path(jsonl_path) == prior.get("units_sha256")
        ):
            entries[doc_id] = prior
            parse_cached += 1
            stats["parsed"] += 1
            n_units = int(prior.get("n_units", 0))
            stats["units"] += n_units
            units_total += n_units
            units_sentence += int(prior.get("n_sentences", 0))
            units_clause += int(prior.get("n_clauses", 0))
            continue
        try:
            units = parse_bytes(rec, raw_bytes, cfg, content_type=_field(rec, "content_type"))
        except ParseError as exc:
            parse_failures.append({"doc_id": doc_id, "url": url, "error": str(exc)})
            stats["parse_failed"] += 1
            if jsonl_path.exists():
                jsonl_path.unlink()
            existing.pop(doc_id, None)
            continue
        except Exception as exc:  # noqa: BLE001 - failures are recorded, never dropped
            parse_failures.append({"doc_id": doc_id, "url": url, "error": f"{type(exc).__name__}: {exc}"})
            stats["parse_failed"] += 1
            if jsonl_path.exists():
                jsonl_path.unlink()
            existing.pop(doc_id, None)
            continue
        payload = units_to_jsonl(units).encode("utf-8")
        write_atomic(jsonl_path, payload)
        n_sent = sum(1 for u in units if u.unit_kind == "sentence")
        n_clause = sum(1 for u in units if u.unit_kind == "clause")
        entry = {
            "doc_id": doc_id,
            "doc_type": doc_type,
            "doc_year": doc_year,
            "url": url,
            "raw_sha256": raw_sha,
            "parser_ver": parser_ver,
            "units_file": jsonl_path.name,
            "units_sha256": sha256_bytes(payload),
            "n_units": len(units),
            "n_sentences": n_sent,
            "n_clauses": n_clause,
        }
        entries[doc_id] = entry
        parsed_now += 1
        stats["parsed"] += 1
        stats["units"] += len(units)
        units_total += len(units)
        units_sentence += n_sent
        units_clause += n_clause
        if processed % 50 == 0:
            # Partial manifest so an interrupted run resumes from cached parses.
            partial = {
                "schema_version": "1.0",
                "parser_ver": parser_ver,
                "partial": True,
                "docs": list(entries.values()),
            }
            write_atomic(manifest_path, (json.dumps(partial, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    attempted = fetch_counts["ok"] + fetch_counts["cached"] + fetch_counts["failed"] + fetch_counts["other"]
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "parser_ver": parser_ver,
        "config_path": str(config_path) if config_path is not None else None,
        "config_sha256": _canonical_cfg_sha(cfg),
        "generated_utc": utc_now(),
        "n_docs": len(records),
        "fetch": {
            "ok": fetch_counts["ok"],
            "cached": fetch_counts["cached"],
            "failed": fetch_counts["failed"],
            "other": fetch_counts["other"],
            "attempted": attempted,
        },
        "parsed_docs": parsed_now,
        "parse_cached": parse_cached,
        "parse_failed": len(parse_failures),
        "units": {"total": units_total, "sentence": units_sentence, "clause": units_clause},
        "per_type": per_type,
        "failures": {"fetch": fetch_failures, "parse": parse_failures},
        "docs": list(entries.values()),
    }
    write_atomic(manifest_path, (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    fetch = summary["fetch"]
    units = summary["units"]
    print(
        f"docs={summary['n_docs']} fetch_ok={fetch['ok']} fetch_cached={fetch['cached']} "
        f"fetch_failed={fetch['failed']} parsed={summary['parsed_docs']} "
        f"parse_cached={summary['parse_cached']} parse_failed={summary['parse_failed']}"
    )
    print(f"units={units['total']} sentences={units['sentence']} clauses={units['clause']}")
    for doc_type in sorted(summary["per_type"]):
        st = summary["per_type"][doc_type]
        print(
            f"  {doc_type}: docs={st['docs']} parsed={st['parsed']} "
            f"parse_failed={st['parse_failed']} units={st['units']}"
        )
    for item in summary["failures"]["fetch"]:
        print(f"FAILED fetch {item['doc_id']} {item['url']}: {item['error']}")
    for item in summary["failures"]["parse"]:
        print(f"FAILED parse {item['doc_id']} {item['url']}: {item['error']}")


def _scan_raw_dir(raw_dir: Path, masters: list[RawDoc], limit: int | None) -> list[RawDoc]:
    docs: list[RawDoc] = []
    for base in masters[:limit] if limit is not None else masters:
        found: Path | None = None
        for ext in (".html", ".pdf"):
            candidate = raw_dir / f"{base.doc_id}{ext}"
            if candidate.is_file():
                found = candidate
                break
        if found is None:
            continue
        docs.append(
            RawDoc(
                doc_id=base.doc_id,
                doc_type=base.doc_type,
                doc_year=base.doc_year,
                url=base.url,
                fetched_utc="",
                sha256=sha256_path(found),
                path=str(found),
                status="cached",
            )
        )
    return docs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch and parse the pinned Federal Reserve corpus for Part B.")
    parser.add_argument("--master-dir", default=str(ROOT / "data" / "master_files"))
    parser.add_argument("--raw-dir", default=str(ROOT / "cache" / "raw_fed"))
    parser.add_argument("--parsed-dir", default=str(ROOT / "cache" / "parsed"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "parser.yaml"))
    parser.add_argument("--rate", type=float, default=1.0, help="requests per second (polite: 0.5-1.0)")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N documents")
    parser.add_argument("--parse-only", action="store_true", help="skip the network; parse already cached raw files")
    parser.add_argument("--download-master", action="store_true", help="download pinned master files if missing")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--backoff", type=float, default=1.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_parser_config(args.config)
    master_dir = Path(args.master_dir)
    raw_dir = Path(args.raw_dir)
    parsed_dir = Path(args.parsed_dir)
    missing = [spec.name for spec in MASTER_SPECS if not (master_dir / spec.name).is_file()]
    if args.download_master or (missing and not args.parse_only):
        ensure_master_files(master_dir)
    masters = load_master_documents(master_dir)

    if args.parse_only:
        manifest_records = load_fetch_manifest(raw_dir / "fetch_manifest.json")
        if manifest_records:
            known = {doc.doc_id for doc in masters}
            records: list[RawDoc | dict[str, Any]] = [r for r in manifest_records if r.doc_id in known]
            if args.limit is not None:
                records = records[: max(0, args.limit)]
        else:
            records = _scan_raw_dir(raw_dir, masters, args.limit)
        if not records:
            print(f"ERROR: no cached raw documents found in {raw_dir}", file=sys.stderr)
            return 1
    else:
        records = fetch_sources(
            master_dir,
            raw_dir,
            rate_per_s=args.rate,
            limit=args.limit,
            timeout=args.timeout,
            max_retries=args.max_retries,
            backoff_s=args.backoff,
        )

    summary = parse_corpus(records, parsed_dir, cfg, config_path=args.config)
    print_summary(summary)
    print(f"manifest: {parsed_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
