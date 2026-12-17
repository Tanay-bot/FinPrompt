"""Deterministic few-shot demo selection (IDs, labels and hashes only on disk)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

VERSION = "1.0"
HASH_PREFIX = "finprompt-demo-v1|"
HASH_RULE = (
    "sha256('finprompt-demo-v1|' + stripped_sentence); ascending per label; "
    "N1=neutral[0], H1=hawkish[0], D1=dovish[0], N2=neutral[1]"
)
SEED = 944601
DEMO_TAGS: tuple[str, ...] = ("N1", "H1", "D1", "N2")
DEMO_SPEC: tuple[tuple[str, int], ...] = (("N1", 2), ("H1", 1), ("D1", 0), ("N2", 2))
FORBIDDEN_CHARS = ('"', "\u201c", "\u201d", ";", "\n", "\r")


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sentence_hash(sentence: str) -> str:
    return hashlib.sha256((HASH_PREFIX + sentence.strip()).encode("utf-8")).hexdigest()


def read_split_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def is_eligible(sentence: str, test_norm: set[str]) -> bool:
    """Eligibility predicate for demo candidates (DESIGN §4.3)."""
    stripped = sentence.strip()
    if not stripped.endswith("."):
        return False
    if any(ch in stripped for ch in FORBIDDEN_CHARS):
        return False
    if re.match(r"^\s*\d", sentence):
        return False
    if not (8 <= len(stripped.split()) <= 25):
        return False
    return normalize_ws(stripped) not in test_norm


def compute_demo_picks(
    train_rows: Sequence[Mapping[str, str]],
    test_rows: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    """Return 4 demo picks (N1, H1, D1, N2) computed from split rows."""
    test_norm = {normalize_ws(row["sentence"]) for row in test_rows}
    cands: dict[int, list[tuple[str, int, Mapping[str, str]]]] = {0: [], 1: [], 2: []}
    for pos, row in enumerate(train_rows):
        sentence = row["sentence"].strip()
        if not is_eligible(sentence, test_norm):
            continue
        label = int(row["label"])
        if label not in cands:
            raise ValueError(f"unexpected label {label!r} in train row {pos}")
        cands[label].append((sentence_hash(sentence), pos, row))
    for label in cands:
        cands[label].sort(key=lambda item: (item[0], item[1]))
    used: dict[int, int] = {0: 0, 1: 0, 2: 0}
    picks: list[dict[str, object]] = []
    for tag, label in DEMO_SPEC:
        idx = used[label]
        used[label] += 1
        if idx >= len(cands[label]):
            raise ValueError(f"not enough eligible train rows for label {label}")
        digest, pos, _row = cands[label][idx]
        picks.append(
            {
                "tag": tag,
                "example_id": f"fomc-{SEED}-train-{pos:04d}",
                "label": label,
                "sha256": digest,
            }
        )
    return picks


def picks_from_csv(train_csv: str | Path, test_csv: str | Path) -> list[dict[str, object]]:
    return compute_demo_picks(read_split_csv(train_csv), read_split_csv(test_csv))


def picks_document(picks: Sequence[Mapping[str, object]]) -> dict[str, object]:
    validate_picks(picks)
    return {"version": VERSION, "hash_rule": HASH_RULE, "picks": [dict(p) for p in picks]}


def validate_picks(picks: Sequence[Mapping[str, object]]) -> None:
    if len(picks) != 4:
        raise ValueError(f"expected 4 demo picks, got {len(picks)}")
    for pick, (tag, label) in zip(picks, DEMO_SPEC):
        if set(pick.keys()) != {"tag", "example_id", "label", "sha256"}:
            raise ValueError(f"demo pick keys invalid for {pick!r}")
        if pick["tag"] != tag:
            raise ValueError(f"expected tag {tag!r}, got {pick['tag']!r}")
        if int(pick["label"]) != label:
            raise ValueError(f"label mismatch for {tag}")
        digest = str(pick["sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"sha256 for {tag} must be 64 lowercase hex chars")
        if not re.fullmatch(rf"fomc-{SEED}-train-\d{{4}}", str(pick["example_id"])):
            raise ValueError(f"example_id for {tag} is not a stable train ID")


def resolve_demos(
    picks: Sequence[Mapping[str, object]],
    train_rows: Sequence[Mapping[str, str]],
) -> list[tuple[int, str]]:
    """Return [(label_id, sentence_text)] in pick order after hash/label checks."""
    validate_picks(picks)
    resolved: list[tuple[int, str]] = []
    for pick in picks:
        example_id = str(pick["example_id"])
        pos = int(example_id.rsplit("-", 1)[1])
        if not (0 <= pos < len(train_rows)):
            raise ValueError(f"demo example_id out of range: {example_id}")
        row = train_rows[pos]
        if f"fomc-{SEED}-train-{pos:04d}" != example_id:
            raise ValueError(f"bad example_id: {example_id}")
        sentence = row["sentence"].strip()
        if sentence_hash(sentence) != pick["sha256"]:
            raise ValueError(f"sha256 mismatch for demo {example_id}")
        if int(row["label"]) != int(pick["label"]):
            raise ValueError(f"label mismatch for demo {example_id}")
        resolved.append((int(pick["label"]), sentence))
    return resolved


def load_picks(path: str | Path) -> list[dict[str, object]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    picks = data["picks"]
    validate_picks(picks)
    return picks


def demos_for(
    shots: str,
    resolved_picks: Sequence[tuple[int, str]] | None,
) -> list[tuple[int, str]] | None:
    """Map a shots level to the demo sequence passed to ``render``."""
    if shots == "k0":
        return None
    picks = list(resolved_picks or [])
    if len(picks) != 4:
        raise ValueError(f"shots={shots!r} requires 4 resolved demos")
    if shots == "k4_A":
        return picks
    if shots == "k4_B":
        picks.reverse()
        return picks
    raise ValueError(f"unknown shots level: {shots!r}")
