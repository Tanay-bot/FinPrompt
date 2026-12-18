"""Own Federal Reserve document parser (fedparse-1.0).

Contract: docs/DESIGN.md §2, §4.7, §5; planning artifact 04 §4.

Raw document bytes -> cleaned body text -> sentence units + clause units.
HTML and PDF extraction use lazy third-party imports (bs4, lxml, pypdf) so
`import attribute.parse_fed` stays light. The parser is deterministic: the same
bytes and parser config produce byte-identical units.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PARSER_VER = "fedparse-1.0"

DEFAULT_ABBREVIATIONS: tuple[str, ...] = (
    "mr.", "mrs.", "ms.", "dr.", "prof.", "jr.", "sr.", "st.", "mt.",
    "u.s.", "u.s.a.", "u.k.", "e.g.", "i.e.", "etc.", "vs.", "v.", "no.", "nos.",
    "inc.", "corp.", "co.", "ltd.", "gov.", "sen.", "rep.", "gen.", "col.", "lt.",
    "sgt.", "capt.", "rev.", "hon.", "jan.", "feb.", "mar.", "apr.", "jun.",
    "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "fig.", "figs.",
    "vol.", "pp.", "p.", "cf.", "al.", "approx.", "est.", "min.", "max.",
    "dept.", "univ.", "assn.", "bros.", "plc.",
)
DEFAULT_CLAUSE_MARKERS: tuple[str, ...] = (
    ";", "but", "however", "although", "though", "even though", "while",
    "whereas", "yet",
)
DEFAULT_REMOVE_TAGS: tuple[str, ...] = (
    "script", "style", "noscript", "iframe", "nav", "header", "footer", "aside",
    "form", "button", "select", "svg", "title",
)
DEFAULT_DROP_PREFIXES: tuple[str, ...] = (
    "nav", "header", "masthead", "footer", "sidebar", "breadcrumb", "share",
    "social", "related", "skip", "banner", "search", "cookie", "menu",
    "subnav", "toplinks", "feedback", "toolbar", "modal", "popup", "alert",
)
DEFAULT_BOILERPLATE_PATTERNS: tuple[str, ...] = (
    r"^\[?return to top( of page)?\]?$",
    r"^\[?back to top\]?$",
    r"^home \|.*",
    r"^last update(d)?:.*",
    r"^to comment on this site.*",
    r"^accessibility\b.*",
    r"^\d{4} (speeches|testimony|minutes|press conferences)$",
    r"^print( this page)?$",
)
CONTENT_SELECTORS: tuple[str, ...] = (
    "#article",
    "div.article",
    "article",
    "main",
    "#content",
    "div.content",
)
CONTAINER_MIN_CHARS = 400
BOILERPLATE_MAX_CHARS = 300
PDF_MIN_CHARS = 20


class ParseError(ValueError):
    """Raised when a document cannot be turned into text/units (recorded, not dropped)."""


@dataclass(frozen=True)
class Unit:
    """One extracted unit: a sentence or a clause span of the cleaned body text."""

    unit_id: str
    doc_id: str
    doc_type: str
    doc_year: int
    url: str
    unit_kind: str  # "sentence" | "clause"
    char_start: int
    char_end: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------- config
def load_parser_config(path: str | Path = "configs/parser.yaml") -> dict[str, Any]:
    """Load and lightly validate `configs/parser.yaml`."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"parser config {path} is not a mapping")
    for key in ("parser_ver", "tau_primary", "tau_sweep"):
        if key not in cfg:
            raise ValueError(f"parser config {path}: missing key {key!r}")
    return cfg


def _section(cfg: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(name)
    return value if isinstance(value, dict) else {}


def _doc_field(raw_doc: Any, name: str) -> Any:
    if isinstance(raw_doc, dict):
        return raw_doc.get(name)
    return getattr(raw_doc, name, None)


# ------------------------------------------------------------------ text clean
def _clean_text(raw: str) -> str:
    text = raw.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    # Join words hyphenated across a source line break: "mone-\ntary" -> "monetary".
    text = re.sub(r"([A-Za-z])-[ \t]*\r?\n[ \t]*([a-z])", r"\1\2", text)
    return " ".join(text.split()).strip()


# ------------------------------------------------------------------ HTML / PDF
def _html_to_text(raw_bytes: bytes, cfg: dict[str, Any] | None = None) -> str:
    try:
        from bs4 import BeautifulSoup, Comment
    except ImportError as exc:  # pragma: no cover - dependency missing in a broken env
        raise ParseError("beautifulsoup4 is required for HTML parsing") from exc

    html_cfg = _section(cfg, "html")
    remove_tags = [str(t).lower() for t in (html_cfg.get("remove_tags") or DEFAULT_REMOVE_TAGS)]
    drop_prefixes = tuple(str(p).lower() for p in (html_cfg.get("drop_id_class_prefixes") or DEFAULT_DROP_PREFIXES))
    pattern_srcs = html_cfg.get("boilerplate_patterns") or DEFAULT_BOILERPLATE_PATTERNS
    patterns = [re.compile(str(p), re.IGNORECASE) for p in pattern_srcs]
    max_chars = int(html_cfg.get("boilerplate_max_chars") or BOILERPLATE_MAX_CHARS)
    min_container_chars = int(html_cfg.get("container_min_chars") or CONTAINER_MIN_CHARS)

    try:
        soup = BeautifulSoup(raw_bytes, "lxml")
    except Exception as exc:
        raise ParseError(f"html parse failed: {type(exc).__name__}: {exc}") from exc

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup.find_all(remove_tags):
        tag.decompose()

    # Drop chrome elements by id/class token prefix (nav, header, footer, ...).
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        tokens: list[str] = []
        ident = tag.get("id")
        if ident:
            tokens.append(str(ident))
        classes = tag.get("class") or []
        if isinstance(classes, str):
            classes = [classes]
        tokens.extend(str(c) for c in classes)
        for token in tokens:
            lowered = token.strip().lower()
            if lowered and any(lowered.startswith(prefix) for prefix in drop_prefixes):
                tag.decompose()
                break

    body = soup.body or soup

    # Drop short boilerplate blocks ("Return to top", legacy font footers, ...).
    for tag in list(body.find_all(["p", "div", "li", "font", "h1", "h2", "h3", "h4", "h5", "h6", "td", "table"])):
        if tag.attrs is None:
            continue
        text = " ".join(tag.get_text(" ", strip=True).split())
        if not text or len(text) > max_chars:
            continue
        if any(rx.fullmatch(text) for rx in patterns):
            tag.decompose()

    container: Any = body
    for selector in CONTENT_SELECTORS:
        candidate = soup.select_one(selector)
        if candidate is not None and len(candidate.get_text(" ", strip=True)) >= min_container_chars:
            container = candidate
            break

    text = _clean_text(container.get_text("\n"))
    if not text or not any(ch.isalnum() for ch in text):
        raise ParseError("no text extracted from html")
    return text


def _pdf_to_text(raw_bytes: bytes, cfg: dict[str, Any] | None = None) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency missing in a broken env
        raise ParseError("pypdf is required for PDF parsing") from exc

    min_chars = int(_section(cfg, "pdf").get("min_chars") or PDF_MIN_CHARS)
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception as exc:
                raise ParseError(f"pdf is encrypted: {type(exc).__name__}") from exc
            if not ok:
                raise ParseError("pdf is encrypted")
        pages: list[str] = []
        for idx, page in enumerate(reader.pages):
            try:
                pages.append(page.extract_text() or "")
            except Exception as exc:
                raise ParseError(f"pdf page {idx + 1} extraction failed: {type(exc).__name__}: {exc}") from exc
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"pdf parse failed: {type(exc).__name__}: {exc}") from exc

    text = _clean_text("\n".join(pages))
    if len(text) < min_chars:
        raise ParseError(f"pdf extracted too little text: {len(text)} chars")
    return text


def extract_text(
    raw_bytes: bytes,
    content_type: str | None = None,
    url: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Convert raw document bytes (HTML or PDF) to cleaned body text."""
    if not raw_bytes:
        raise ParseError("empty document")
    ctype = (content_type or "").lower()
    url_path = (url or "").split("?", 1)[0].lower()
    is_pdf = "pdf" in ctype or url_path.endswith(".pdf") or raw_bytes[:1024].lstrip().startswith(b"%PDF")
    if is_pdf:
        return _pdf_to_text(raw_bytes, cfg)
    return _html_to_text(raw_bytes, cfg)


# ------------------------------------------------------------------- sentences
_PUNCT_RE = re.compile(r"[.!?…]+[\"'”’)\]]*")
_INITIAL_RE = re.compile(r"^[A-Za-z]\.$")


def _abbreviation_set(cfg: dict[str, Any] | None) -> set[str]:
    sent_cfg = _section(cfg, "sentence")
    items = sent_cfg.get("abbreviations") or DEFAULT_ABBREVIATIONS
    out = set()
    for item in items:
        low = str(item).strip().lower()
        out.add(low)
        out.add(low.rstrip("."))
    return out


def segment_sentences(text: str, cfg: dict[str, Any] | None = None) -> list[tuple[int, int, str]]:
    """Split `text` into (char_start, char_end, sentence) with abbreviation guards."""
    if not text:
        return []
    sent_cfg = _section(cfg, "sentence")
    require_capital = bool(sent_cfg.get("require_capital_after_period", True))
    abbr = _abbreviation_set(cfg)
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)

    for match in _PUNCT_RE.finditer(text):
        if match.start() < start:
            continue
        punct = match.group(0)
        is_period = punct[0] == "."
        if (
            is_period
            and 0 < match.start() < n - 1
            and text[match.start() - 1].isdigit()
            and text[match.start() + 1].isdigit()
        ):
            continue  # decimal number such as 2.5
        end = match.end()
        j = end
        while j < n and text[j].isspace():
            j += 1
        if j < n:
            nxt = text[j]
            if is_period:
                k = match.start()
                while k > start and not text[k - 1].isspace():
                    k -= 1
                token = text[k : match.start() + 1]
                token = token.lstrip("\"'([“‘").lower()
                if token in abbr:
                    continue
                if _INITIAL_RE.match(token):
                    continue
                if require_capital and not (nxt.isupper() or nxt.isdigit() or nxt in "\"'“‘(["):
                    continue
        if end > start:
            spans.append((start, end))
        start = j

    if start < n:
        spans.append((start, n))

    sentences: list[tuple[int, int, str]] = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e and any(ch.isalnum() for ch in text[s:e]):
            sentences.append((s, e, text[s:e]))
    return sentences


# --------------------------------------------------------------------- clauses
def _marker_regex(markers: list[str]) -> re.Pattern[str] | None:
    words = sorted({m.strip() for m in markers if re.search(r"[A-Za-z]", m)}, key=len, reverse=True)
    if not words:
        return None
    parts = [re.escape(m).replace(r"\ ", r"\s+") for m in words]
    return re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(parts) + r")(?![A-Za-z0-9_])", re.IGNORECASE)


def split_clauses(sentence: str, cfg: dict[str, Any] | None = None) -> list[tuple[int, int, str]]:
    """Split one sentence at ';' and contrast markers; return (start, end, text) spans.

    Word markers start the right-hand span; ';' stays with the left-hand span and
    is trimmed from both ends of every span. Offsets are relative to `sentence`.
    """
    clause_cfg = _section(cfg, "clause")
    markers = [str(m) for m in (clause_cfg.get("markers") or DEFAULT_CLAUSE_MARKERS)]
    if not sentence:
        return []
    word_rx = _marker_regex(markers)
    punct_markers = [m for m in markers if not re.search(r"[A-Za-z]", m) and m.strip()]

    cuts: list[int] = []
    if word_rx is not None:
        for m in word_rx.finditer(sentence):
            cuts.append(m.start())
    for pm in punct_markers:
        start = 0
        while True:
            idx = sentence.find(pm, start)
            if idx < 0:
                break
            cuts.append(idx + len(pm))
            start = idx + len(pm)
    cuts = sorted({c for c in cuts if 0 < c < len(sentence)})
    bounds = [0] + cuts + [len(sentence)]
    trim_chars = " \t\r\n;,:"
    out: list[tuple[int, int, str]] = []
    for a, b in zip(bounds, bounds[1:]):
        s, e = a, b
        while s < e and sentence[s] in trim_chars:
            s += 1
        while e > s and sentence[e - 1] in trim_chars:
            e -= 1
        if s < e and any(ch.isalnum() for ch in sentence[s:e]):
            out.append((s, e, sentence[s:e]))
    return out


# ----------------------------------------------------------------------- parse
def parse_bytes(
    raw_doc: Any,
    raw_bytes: bytes,
    parser_cfg: dict[str, Any] | None = None,
    *,
    content_type: str | None = None,
) -> list[Unit]:
    """Parse raw document bytes into sentence units followed by clause units."""
    cfg = parser_cfg or {}
    doc_id = str(_doc_field(raw_doc, "doc_id"))
    doc_type = str(_doc_field(raw_doc, "doc_type"))
    doc_year = _doc_field(raw_doc, "doc_year")
    url = str(_doc_field(raw_doc, "url") or "")
    if doc_year is None:
        raise ParseError(f"{doc_id}: doc_year is required")
    ctype = content_type or _doc_field(raw_doc, "content_type")

    text = extract_text(raw_bytes, content_type=ctype, url=url, cfg=cfg)
    sentences = segment_sentences(text, cfg)
    if not sentences:
        raise ParseError(f"{doc_id}: no sentences found")

    units: list[Unit] = []
    for idx, (s, e, sent) in enumerate(sentences, start=1):
        units.append(
            Unit(
                unit_id=f"{doc_id}-s-{idx:04d}",
                doc_id=doc_id,
                doc_type=doc_type,
                doc_year=int(doc_year),
                url=url,
                unit_kind="sentence",
                char_start=s,
                char_end=e,
                text=sent,
            )
        )
    min_clauses = int(_section(cfg, "clause").get("min_clauses") or 2)
    clause_ord = 0
    for s, _e, sent in sentences:
        parts = split_clauses(sent, cfg)
        if len(parts) < max(2, min_clauses):
            continue
        for cs, ce, ctext in parts:
            clause_ord += 1
            units.append(
                Unit(
                    unit_id=f"{doc_id}-c-{clause_ord:04d}",
                    doc_id=doc_id,
                    doc_type=doc_type,
                    doc_year=int(doc_year),
                    url=url,
                    unit_kind="clause",
                    char_start=s + cs,
                    char_end=s + ce,
                    text=ctext,
                )
            )
    return units


def parse_document(raw_doc: Any, parser_cfg: dict[str, Any] | str | Path | None = None) -> list[Unit]:
    """Parse one cached raw document (DESIGN §5 interface)."""
    cfg: dict[str, Any] | None
    if isinstance(parser_cfg, (str, Path)):
        cfg = load_parser_config(parser_cfg)
    else:
        cfg = parser_cfg
    doc_id = str(_doc_field(raw_doc, "doc_id"))
    raw_path = _doc_field(raw_doc, "path")
    if not raw_path:
        raise ParseError(f"{doc_id}: raw document has no cache path")
    path = Path(str(raw_path))
    if not path.is_file():
        raise ParseError(f"{doc_id}: raw file missing: {path}")
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ParseError(f"{doc_id}: cannot read raw file: {exc}") from exc
    return parse_bytes(raw_doc, raw_bytes, cfg)


def units_to_jsonl(units: list[Unit]) -> str:
    """Deterministic JSONL: one Unit per line in fixed field order."""
    return "".join(json.dumps(u.to_dict(), ensure_ascii=False) + "\n" for u in units)
