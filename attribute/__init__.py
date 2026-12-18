"""Part B — error attribution: fetch Fed sources, parse documents, align, evaluate.

Heavy parsing libraries (bs4, lxml, pypdf) are imported lazily inside functions so
`import attribute` stays light. Owned by partb-data (fetch_sources, parse_fed) and
partb-eval (align, evaluate_pair).
"""

from __future__ import annotations


def __getattr__(name: str):  # pragma: no cover - convenience lazy re-exports
    if name in ("RawDoc", "FetchRecord", "fetch_sources", "load_master_documents"):
        from attribute import fetch_sources

        return getattr(fetch_sources, name)
    if name in ("Unit", "ParseError", "parse_document", "parse_bytes", "load_parser_config"):
        from attribute import parse_fed

        return getattr(parse_fed, name)
    raise AttributeError(f"module 'attribute' has no attribute {name!r}")
