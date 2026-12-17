"""Single source of truth for the finprompt prompt-format perturbation space."""

from __future__ import annotations

# Fixed key order used everywhere (config IDs, JSON files, OFAT enumeration).
KEYS: tuple[str, ...] = (
    "separator",
    "order",
    "verbalizer",
    "casing",
    "whitespace",
    "delimiter",
    "enumeration",
    "shots",
)

# Level 0 of each factor is the base level.
LEVELS: dict[str, list[str]] = {
    "separator": ["newline", "pipe", "colon"],
    "order": ["inst_first", "text_first"],
    "verbalizer": ["hdn", "ten", "abc"],
    "casing": ["lower", "title", "upper"],
    "whitespace": ["single", "double", "trailing"],
    "delimiter": ["bare", "quoted", "tagged"],
    "enumeration": ["inline", "bulleted", "numbered"],
    "shots": ["k0", "k4_A", "k4_B"],
}

BASE_CONFIG: dict[str, str] = {key: LEVELS[key][0] for key in KEYS}

INSTR = "Classify the monetary policy stance expressed in the following FOMC sentence."
CUE = "Answer with exactly one label."

# Option order is fixed for every config: hawkish, dovish, neutral.
OPT_ORDER: tuple[str, ...] = ("hawkish", "dovish", "neutral")

GLOSS: dict[str, str] = {
    "hawkish": "a tightening stance on monetary policy",
    "dovish": "an easing stance on monetary policy",
    "neutral": "neither a tightening nor an easing stance",
}

VERB: dict[str, dict[str, str]] = {
    "hdn": {"hawkish": "hawkish", "dovish": "dovish", "neutral": "neutral"},
    "ten": {"hawkish": "tightening", "dovish": "easing", "neutral": "neutral"},
    "abc": {"hawkish": "A", "dovish": "B", "neutral": "C"},
}

CASING = {"lower": str.lower, "title": str.title, "upper": str.upper}

LABEL_NAMES: dict[int, str] = {0: "dovish", 1: "hawkish", 2: "neutral"}
LABEL_IDS: dict[str, int] = {name: label for label, name in LABEL_NAMES.items()}

SEPARATORS: dict[str, str] = {"newline": "\n", "pipe": " | ", "colon": ": "}

# Three probe strings used to decide whether two configs render identical prompts.
PROBES: tuple[str, ...] = (
    "Inflation has remained elevated in recent months.",
    'Officials said "patience" is warranted; growth is slowing.',
    "The Committee raised the target range by 25 basis points in 2023.",
)

# Synthetic demo sentences (never real dataset text) used for grid dedupe.
SAMPLE_DEMOS: tuple[tuple[int, str], ...] = (
    (1, "Demo sentence one."),
    (1, "Demo sentence two."),
    (0, "Demo sentence three."),
    (2, "Demo sentence four."),
)
