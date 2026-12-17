"""The only function that builds LLM prompts for finprompt."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .config import config_id as _config_id
from .config import load_config
from .factors import (
    CASING,
    CUE,
    GLOSS,
    INSTR,
    LABEL_IDS,
    LABEL_NAMES,
    OPT_ORDER,
    SEPARATORS,
    VERB,
)


@dataclass(frozen=True)
class RenderedPrompt:
    config_id: str
    text: str
    prompt_hash: str
    label_tokens: dict[str, int]


def _option_block(cfg: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    casing = CASING[cfg["casing"]]
    verb = VERB[cfg["verbalizer"]]
    tokens = {name: casing(verb[name]) for name in OPT_ORDER}
    items = [f"{tokens[name]}: {GLOSS[name]}" for name in OPT_ORDER]
    enum = cfg["enumeration"]
    if enum == "inline":
        opts = "; ".join(items)
    elif enum == "bulleted":
        opts = "\n".join("- " + item for item in items)
    elif enum == "numbered":
        opts = "\n".join(f"{i + 1}. {item}" for i, item in enumerate(items))
    else:  # pragma: no cover - load_config already rejects unknown levels
        raise ValueError(f"unknown enumeration: {enum!r}")
    return opts, tokens


def _delimiter(kind: str, sentence: str) -> str:
    if kind == "bare":
        return sentence
    if kind == "quoted":
        return f'"{sentence}"'
    if kind == "tagged":
        return f"<sentence>{sentence}</sentence>"
    raise ValueError(f"unknown delimiter: {kind!r}")  # pragma: no cover


def _validate_demos(
    shots: str, demos: Sequence[tuple[int, str]] | None
) -> list[tuple[int, str]]:
    if shots == "k0":
        if demos:
            raise ValueError("demos are not allowed for shots='k0'")
        return []
    if demos is None:
        raise ValueError(f"shots={shots!r} requires exactly 4 demos")
    items = list(demos)
    if len(items) != 4:
        raise ValueError(f"shots={shots!r} requires exactly 4 demos, got {len(items)}")
    out: list[tuple[int, str]] = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each demo must be a (label_id, sentence_text) pair")
        label_id, sentence = item
        if isinstance(label_id, bool) or label_id not in (0, 1, 2):
            raise ValueError(f"demo label_id must be 0, 1 or 2, got {label_id!r}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError("demo sentence_text must be a non-empty string")
        out.append((int(label_id), sentence))
    if shots == "k4_B":
        out.reverse()
    return out


def render(
    config: Mapping[str, str],
    sentence: str,
    demos: Sequence[tuple[int, str]] | None = None,
) -> RenderedPrompt:
    """Render one prompt. ``demos`` is a sequence of (label_id, sentence_text) pairs."""
    cfg = load_config(config)
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("sentence must be a non-empty string")
    shots = cfg["shots"]
    demo_items = _validate_demos(shots, demos)
    options, tokens = _option_block(cfg)

    fields: list[str] = [INSTR, options]
    if shots != "k0":
        for label_id, demo_sentence in demo_items:
            label_name = LABEL_NAMES[label_id]
            fields.append(
                f"Sentence: {_delimiter(cfg['delimiter'], demo_sentence)}\n"
                f"Label: {tokens[label_name]}"
            )
    input_field = f"Sentence: {_delimiter(cfg['delimiter'], sentence)}"
    if cfg["order"] == "inst_first":
        fields.extend([input_field, CUE])
    else:
        fields = [input_field, *fields, CUE]

    text = SEPARATORS[cfg["separator"]].join(fields)
    if cfg["whitespace"] == "double":
        text = text.replace("\n", "\n\n")
    elif cfg["whitespace"] == "trailing":
        text = "\n".join(line + " " for line in text.split("\n"))

    label_tokens = {tokens[name].lower(): LABEL_IDS[name] for name in OPT_ORDER}
    return RenderedPrompt(
        config_id=_config_id(cfg),
        text=text,
        prompt_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        label_tokens=label_tokens,
    )
