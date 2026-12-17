#!/usr/bin/env python3
"""Generate or verify the frozen prompt-format grids and demo metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perturb.demos import picks_document, picks_from_csv, validate_picks  # noqa: E402
from perturb.sampling import (  # noqa: E402
    API_CONFIGS,
    LOCAL_CONFIGS,
    OFAT_COUNT,
    RANDOM_COUNT,
    build_ofat_document,
    build_random40_document,
    class_stats,
    equivalence_classes,
)

DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_TRAIN = REPO_ROOT / "data" / "fomc_communication" / "train.csv"
DEFAULT_TEST = REPO_ROOT / "data" / "fomc_communication" / "test.csv"


def _dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _demo_csvs(args: argparse.Namespace) -> tuple[Path, Path] | None:
    if args.train_csv or args.test_csv:
        train = Path(args.train_csv) if args.train_csv else DEFAULT_TRAIN
        test = Path(args.test_csv) if args.test_csv else DEFAULT_TEST
        if not train.is_file() or not test.is_file():
            raise SystemExit(f"CSV not found: {train} / {test}")
        return train, test
    if DEFAULT_TRAIN.is_file() and DEFAULT_TEST.is_file():
        return DEFAULT_TRAIN, DEFAULT_TEST
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write grid and demo JSON files")
    mode.add_argument(
        "--check", action="store_true", help="recompute and compare with committed files"
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--test-csv", default=None)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    classes = equivalence_classes()
    stats = class_stats(classes)
    print(
        "counts:",
        json.dumps(
            {
                "raw": stats["raw_configs"],
                "unique_classes": stats["unique_classes"],
                "singletons": stats["singletons"],
                "pairs": stats["pairs"],
                "quads": stats["quads"],
                "ofat": OFAT_COUNT,
                "random": RANDOM_COUNT,
                "local": LOCAL_CONFIGS,
                "api": API_CONFIGS,
            }
        ),
    )
    expected = {
        "raw_configs": 4374,
        "unique_classes": 3792,
        "singletons": 3234,
        "pairs": 546,
        "quads": 12,
        "max_members": 4,
    }
    if stats != expected:
        print(f"ERROR: class statistics {stats} != expected {expected}", file=sys.stderr)
        return 1
    if (OFAT_COUNT, RANDOM_COUNT, LOCAL_CONFIGS, API_CONFIGS) != (16, 40, 56, 28):
        print("ERROR: grid counts changed", file=sys.stderr)
        return 1

    ofat_doc = build_ofat_document()
    random_doc = build_random40_document()
    csvs = _demo_csvs(args)
    demos_doc = picks_document(picks_from_csv(*csvs)) if csvs else None

    if args.write:
        if demos_doc is None:
            print(
                "ERROR: --write needs --train-csv/--test-csv or "
                "data/fomc_communication/{train,test}.csv",
                file=sys.stderr,
            )
            return 1
        out_dir.mkdir(parents=True, exist_ok=True)
        _dump(out_dir / "grid_ofat.json", ofat_doc)
        _dump(out_dir / "grid_random40.json", random_doc)
        _dump(out_dir / "demos_fomc.json", demos_doc)
        print(f"wrote grids and demo metadata to {out_dir}")
        return 0

    ok = True
    for name, doc in (("grid_ofat.json", ofat_doc), ("grid_random40.json", random_doc)):
        path = out_dir / name
        if not path.is_file():
            print(f"MISMATCH: missing {path}")
            ok = False
        elif _load(path) != doc:
            print(f"MISMATCH: {path} differs from the recomputed document")
            ok = False
    demos_path = out_dir / "demos_fomc.json"
    if not demos_path.is_file():
        print(f"MISMATCH: missing {demos_path}")
        ok = False
    elif demos_doc is not None:
        if _load(demos_path) != demos_doc:
            print(f"MISMATCH: {demos_path} differs from recomputed demo picks")
            ok = False
    else:
        try:
            data = _load(demos_path)
            if not isinstance(data, dict) or set(data.keys()) != {"version", "hash_rule", "picks"}:
                raise ValueError("unexpected top-level keys")
            validate_picks(data["picks"])
        except Exception as exc:  # noqa: BLE001 - report any malformed JSON clearly
            print(f"MISMATCH: {demos_path} invalid: {exc}")
            ok = False
        else:
            print("note: dataset CSVs not found; demo picks checked structurally only")
    if not ok:
        return 1
    print("OK: grids and demos match the frozen spec")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
