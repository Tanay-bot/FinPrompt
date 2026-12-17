"""Meaning-preservation checks for prompt-format perturbations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .config import load_config
from .factors import CUE, GLOSS, INSTR, OPT_ORDER, SAMPLE_DEMOS
from .render import render

SENTENCE = "Inflation has remained elevated in recent months."


def option_order_preserved(text: str) -> bool:
    positions = [text.find(GLOSS[name]) for name in OPT_ORDER]
    return all(pos >= 0 for pos in positions) and positions == sorted(positions)


def fixed_strings_present(text: str) -> bool:
    return INSTR in text and CUE in text and all(GLOSS[name] in text for name in OPT_ORDER)


def label_tokens_consistent(label_tokens: Mapping[str, int]) -> bool:
    return sorted(label_tokens.values()) == [0, 1, 2] and all(
        isinstance(token, str) and token == token.lower() for token in label_tokens
    )


def assert_meaning_preserved(
    config: Mapping[str, str],
    sentence: str = SENTENCE,
    demos: Sequence[tuple[int, str]] | None = None,
) -> None:
    """Assert fixed wording, option order, sentence text and label map are intact."""
    cfg = load_config(config)
    if cfg["shots"] == "k0":
        demos = None
    elif demos is None:
        demos = SAMPLE_DEMOS
    rendered = render(cfg, sentence, demos=demos)
    text = rendered.text
    assert fixed_strings_present(text), f"fixed wording missing for {cfg}"
    assert option_order_preserved(text), f"option order changed for {cfg}"
    assert sentence in text, f"sentence text missing for {cfg}"
    assert label_tokens_consistent(rendered.label_tokens), f"label tokens wrong for {cfg}"
