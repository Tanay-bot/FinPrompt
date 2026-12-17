"""Exhaustive config space, OFAT and seeded random-40 sampling."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from itertools import product

from .config import config_id, load_config
from .factors import BASE_CONFIG, KEYS, LEVELS, PROBES, SAMPLE_DEMOS
from .render import render

GRID_VERSION = "1.0"
GRID_SEED = 20261217
OFAT_COUNT = 16
RANDOM_COUNT = 40
API_RANDOM_COUNT = 12
LOCAL_CONFIGS = OFAT_COUNT + RANDOM_COUNT
API_CONFIGS = OFAT_COUNT + API_RANDOM_COUNT


def all_configs() -> list[dict[str, str]]:
    """All 4,374 raw combinations in fixed product order."""
    return [dict(zip(KEYS, combo)) for combo in product(*(LEVELS[k] for k in KEYS))]


def probe_key(config: Mapping[str, str]) -> tuple[str, ...]:
    """Rendered prompts on the three probe sentences (with synthetic demos)."""
    demos = None if config["shots"] == "k0" else SAMPLE_DEMOS
    return tuple(render(config, probe, demos=demos).text for probe in PROBES)


def equivalence_classes() -> dict[tuple[str, ...], list[dict[str, str]]]:
    """Map probe-prompt tuple -> member configs in product order."""
    classes: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for config in all_configs():
        classes.setdefault(probe_key(config), []).append(config)
    return classes


def class_stats(classes: Mapping[tuple[str, ...], Sequence[dict[str, str]]]) -> dict[str, int]:
    sizes = [len(members) for members in classes.values()]
    return {
        "raw_configs": len(all_configs()),
        "unique_classes": len(sizes),
        "singletons": sum(1 for n in sizes if n == 1),
        "pairs": sum(1 for n in sizes if n == 2),
        "quads": sum(1 for n in sizes if n == 4),
        "max_members": max(sizes),
    }


def ofat_configs() -> list[dict[str, str]]:
    """Base config followed by the 15 one-factor changes in fixed order."""
    base = load_config(BASE_CONFIG)
    configs = [base]
    for key in KEYS:
        for level in LEVELS[key][1:]:
            configs.append({**base, key: level})
    return configs


def random40_configs() -> list[dict[str, str]]:
    """40 seeded draws from the non-OFAT equivalence classes (sample order)."""
    classes = equivalence_classes()
    ofat_keys = {probe_key(c) for c in ofat_configs()}
    remaining = [members[0] for key, members in classes.items() if key not in ofat_keys]
    return random.Random(GRID_SEED).sample(remaining, RANDOM_COUNT)


def vary_label(config: Mapping[str, str]) -> str:
    diffs = [f"{key}={config[key]}" for key in KEYS if config[key] != BASE_CONFIG[key]]
    return "base" if not diffs else "; ".join(diffs)


def _ordered(config: Mapping[str, str]) -> dict[str, str]:
    return {key: config[key] for key in KEYS}


def build_ofat_document() -> dict[str, object]:
    configs = []
    for index, cfg in enumerate(ofat_configs()):
        configs.append(
            {
                "index": index,
                "config_id": config_id(cfg),
                "label": vary_label(cfg),
                "config": _ordered(cfg),
            }
        )
    return {
        "version": GRID_VERSION,
        "base_config_id": config_id(BASE_CONFIG),
        "configs": configs,
    }


def build_random40_document() -> dict[str, object]:
    configs = []
    for sample_index, cfg in enumerate(random40_configs()):
        configs.append(
            {
                "sample_index": sample_index,
                "config_id": config_id(cfg),
                "api_reduced": sample_index < API_RANDOM_COUNT,
                "config": _ordered(cfg),
            }
        )
    return {"version": GRID_VERSION, "seed": GRID_SEED, "configs": configs}


def api28_ids() -> list[str]:
    """Config IDs of the designed API reduced set: OFAT 16 + first 12 random."""
    return [config_id(c) for c in ofat_configs()] + [
        config_id(c) for c in random40_configs()[:API_RANDOM_COUNT]
    ]
