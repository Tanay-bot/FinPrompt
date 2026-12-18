"""Offline tests for Part B source fetching and the fedparse-1.0 parser (T16).

Synthetic HTML/PDF/master-file fixtures only: no network, no dataset sentences,
no real Federal Reserve text. The real master-file check is skipped when the
gitignored data/ directory is absent (as in CI).
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribute.fetch_sources import (  # noqa: E402
    MASTER_BASE_URL,
    MASTER_SPECS,
    MasterSpec,
    RawDoc,
    ensure_master_files,
    fetch_sources,
    load_master_documents,
    sha256_path,
)
from attribute.parse_fed import (  # noqa: E402
    ParseError,
    extract_text,
    load_parser_config,
    parse_bytes,
    parse_document,
    segment_sentences,
    split_clauses,
    units_to_jsonl,
)

CFG = load_parser_config(ROOT / "configs" / "parser.yaml")


# ------------------------------------------------------------------- builders
def _make_pdf(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


def _col_letter(idx: int) -> str:
    out = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _write_xlsx(path: Path, rows: list[list[object]], inline: bool = False) -> None:
    """Write a tiny single-sheet xlsx with shared strings (or inline strings)."""
    shared: list[str] = []
    sheet_rows: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_idx, value in enumerate(row):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if value is None:
                continue
            if isinstance(value, (int, float)):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                text = escape(str(value))
                if inline:
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
                else:
                    shared.append(str(value))
                    cells.append(f'<c r="{ref}" t="s"><v>{len(shared) - 1}</v></c>')
        sheet_rows.append(f'<row r="{r_idx}">' + "".join(cells) + "</row>")
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook = (
        f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{ns}" xmlns:r="{rns}">'
        '<sheets><sheet name="in" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    )
    sheet = (
        f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{ns}"><sheetData>'
        + "".join(sheet_rows)
        + "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
        if shared:
            items = "".join(f"<si><t>{escape(s)}</t></si>" for s in shared)
            zf.writestr(
                "xl/sharedStrings.xml",
                f'<?xml version="1.0" encoding="UTF-8"?><sst xmlns="{ns}">{items}</sst>',
            )


def _spec(
    name: str, kind: str, doc_type: str, prefix: str, digits: int, rows: int, path: Path, url_col: str, year_col: str
) -> MasterSpec:
    return MasterSpec(
        name=name,
        kind=kind,
        doc_type=doc_type,
        prefix=prefix,
        digits=digits,
        expected_rows=rows,
        sha256=sha256_path(path),
        url_column=url_col,
        year_column=year_col,
    )


def _make_master_dir(tmp_path: Path) -> tuple[Path, tuple[MasterSpec, ...]]:
    master = tmp_path / "master_files"
    master.mkdir()
    mm = master / "mm.xlsx"
    _write_xlsx(
        mm,
        [
            ["Year", "Date", "EventType", "Url"],
            [1996, "January 30-31", "Meeting", "/fomc/minutes/19960130.htm"],
            [1996, "March 26", "Meeting", "/fomc/minutes/19960326.htm"],
        ],
    )
    pc = master / "pc.xlsx"
    _write_xlsx(
        pc,
        [
            ["Year", "Url", "TranscriptUrl"],
            [2011, "/monetarypolicy/fomcpresconf20110427.htm", "/mediacenter/files/FOMCpresconf20110427.pdf"],
        ],
        inline=True,
    )
    sp = master / "sp.csv"
    with sp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Date", "Title", "Url"])
        writer.writerow(["December 19, 1996", "Example title", "/boarddocs/speeches/1996/19961219.htm"])
        writer.writerow(["December 6, 1996", "Second title", "/boarddocs/speeches/1996/19961206.htm"])
    specs = (
        _spec("mm.xlsx", "xlsx", "minutes", "mm", 3, 2, mm, "Url", "Year"),
        _spec("pc.xlsx", "xlsx", "press_conference", "pc", 2, 1, pc, "TranscriptUrl", "Year"),
        _spec("sp.csv", "csv", "speech", "sp", 4, 2, sp, "Url", "Date"),
    )
    return master, specs


def _load_build_corpus():
    path = ROOT / "scripts" / "build_corpus.py"
    spec = importlib.util.spec_from_file_location("build_corpus_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------- config
def test_parser_config_values_and_master_pins():
    assert CFG["parser_ver"] == "fedparse-1.0"
    assert CFG["tau_primary"] == 0.90
    assert CFG["tau_sweep"] == [0.80, 0.90, 0.95]
    assert set(CFG["clause"]["markers"]) == {
        ";", "but", "however", "although", "though", "even though", "while", "whereas", "yet",
    }
    assert CFG["normalization"]["unicode_form"] == "NFKC"
    assert CFG["normalization"]["lowercase"] is True
    pins = CFG["master_files"]
    assert pins["repo"] == "gtfintechlab/fomc-hawkish-dovish"
    assert pins["total_rows"] == 1327
    assert len(pins["files"]) == len(MASTER_SPECS)
    for pin, spec in zip(pins["files"], MASTER_SPECS):
        assert pin["name"] == spec.name
        assert pin["sha256"] == spec.sha256
        assert pin["expected_rows"] == spec.expected_rows
        assert pin["doc_type"] == spec.doc_type
        assert pin["prefix"] == spec.prefix
        assert pin["digits"] == spec.digits
        assert pin["url_column"] == spec.url_column
    assert sum(s.expected_rows for s in MASTER_SPECS) == 1327
    assert (230, 63, 1034) == tuple(s.expected_rows for s in MASTER_SPECS)


# ----------------------------------------------------------------------- html
def test_html_main_body_removes_chrome_entities_and_hyphen_breaks():
    html = b"""<!DOCTYPE html>
    <html><head><title>Page title text</title>
    <style>.x { color: red; }</style>
    <script>var navtext = "script text must vanish";</script></head>
    <body>
      <div id="top"><nav>Navigation menu text</nav></div>
      <header class="headerMasthead">Masthead text</header>
      <div class="share-tools">Share this page text</div>
      <div id="article">
        <!-- comment text must vanish -->
        <p>The Committee said mone-
        tary policy &amp; the U.S. economy&nbsp;grew 2.5 percent.</p>
        <p>Committee members agreed that risks were balanced.</p>
      </div>
      <aside class="related-links">Related links text</aside>
      <div class="footer">Footer text</div>
    </body></html>"""
    text = extract_text(html, content_type="text/html", url="https://example.test/a.html", cfg=CFG)
    assert "monetary policy & the U.S. economy grew 2.5 percent." in text
    assert "Committee members agreed that risks were balanced." in text
    forbidden_items = (
        "script text", "Navigation menu", "Masthead", "Share this page", "comment text",
        "Related links", "Footer text", "Page title",
    )
    for forbidden in forbidden_items:
        assert forbidden not in text


def test_legacy_uppercase_table_layout_keeps_content_drops_boilerplate():
    legacy = b"""<HTML><HEAD><TITLE>Old style page</TITLE></HEAD><BODY>
    <TITLE>Old style page</TITLE>
    <TABLE WIDTH="600"><TR><TD><P>Remarks by Example Speaker</P></TD></TR></TABLE>
    <TABLE WIDTH="600"><TR><TD><P>Inflation remained elevated, but the Committee
    expected it to decline.</P></TD></TR></TABLE>
    <P>Return to top</P>
    <P>1996 Speeches</P>
    <FONT SIZE="2">Home | Accessibility To comment on this site, please fill out our form.</FONT>
    <SCRIPT>var x = 1;</SCRIPT>
    </BODY></HTML>"""
    text = extract_text(legacy, content_type="text/html", url="https://example.test/legacy.htm", cfg=CFG)
    assert "Inflation remained elevated, but the Committee expected it to decline." in text
    for forbidden in ("Old style page", "Return to top", "1996 Speeches", "Home |", "comment on this site", "var x"):
        assert forbidden not in text


def test_html_keeps_print_friendly_content_wrapper_and_drops_bracketed_top_link():
    # Modern Fed pages can wrap the whole article body in <div id="printThis">.
    html = b"""<html><body>
    <div id="content"><div id="printThis" class="generalContentText">
      <p>Committee members discussed the economic outlook and policy options at length.</p>
      <p>[Return to top]</p>
      <p>They agreed that further data would inform the timing of adjustments to the target range.</p>
    </div></div></body></html>"""
    text = extract_text(html, content_type="text/html", cfg=CFG)
    assert "discussed the economic outlook" in text
    assert "timing of adjustments" in text
    assert "Return to top" not in text


def test_empty_html_is_a_parse_failure():
    with pytest.raises(ParseError):
        extract_text(b"<html><body><script>only()</script></body></html>", content_type="text/html", cfg=CFG)
    with pytest.raises(ParseError):
        extract_text(b"", cfg=CFG)


# ---------------------------------------------------------------- segmentation
def test_sentence_segmentation_guards_abbreviations_decimals_and_quotes():
    text = (
        'Mr. Smith said the U.S. economy grew 2.5 percent in the first quarter. '
        '"The outlook remains uncertain," he noted; e.g. risks were balanced. '
        "Dr. J. P. Jones agreed, however, with the assessment."
    )
    sents = segment_sentences(text, CFG)
    assert len(sents) == 3
    expected = [
        "Mr. Smith said the U.S. economy grew 2.5 percent in the first quarter.",
        '"The outlook remains uncertain," he noted; e.g. risks were balanced.',
        "Dr. J. P. Jones agreed, however, with the assessment.",
    ]
    assert [s[2] for s in sents] == expected
    for start, end, sent in sents:
        assert text[start:end] == sent


def test_sentence_segmentation_final_sentence_without_period_and_empty():
    text = "The first sentence ends here. And the trailing one has no stop"
    sents = segment_sentences(text, CFG)
    assert [s[2] for s in sents] == ["The first sentence ends here.", "And the trailing one has no stop"]
    assert segment_sentences("", CFG) == []
    assert segment_sentences("   ", CFG) == []


# --------------------------------------------------------------------- clauses
def test_clause_spans_markers_offsets_and_word_boundaries():
    sentence = (
        "Inflation remained high, but growth slowed; meanwhile, risks were balanced, "
        "however, the Committee stayed cautious."
    )
    parts = split_clauses(sentence, CFG)
    assert [p[2] for p in parts] == [
        "Inflation remained high",
        "but growth slowed",
        "meanwhile, risks were balanced",
        "however, the Committee stayed cautious.",
    ]
    for start, end, seg in parts:
        assert sentence[start:end] == seg
        assert start < end

    # "meanwhile", "butter" and "yesterday" contain marker letters but are not markers.
    single = "Meanwhile the butter market was calm and yesterday was quiet."
    assert len(split_clauses(single, CFG)) == 1
    # "although" must not also match "though" inside it.
    assert [p[2] for p in split_clauses("Growth slowed although inflation stayed high.", CFG)] == [
        "Growth slowed",
        "although inflation stayed high.",
    ]


# ----------------------------------------------------------------------- units
def test_parse_bytes_units_fields_offsets_and_determinism():
    html = (
        b"<html><body><div id='article'><p>Inflation remained elevated; risks were balanced. "
        b"Members agreed that policy should stay restrictive.</p></div></body></html>"
    )
    raw = RawDoc(
        doc_id="mm-001",
        doc_type="minutes",
        doc_year=2024,
        url="https://www.federalreserve.gov/fomc/minutes/20240131.htm",
        status="ok",
    )
    units = parse_bytes(raw, html, CFG, content_type="text/html")
    kinds = [u.unit_kind for u in units]
    assert kinds == ["sentence", "sentence", "clause", "clause"]
    assert [u.unit_id for u in units] == ["mm-001-s-0001", "mm-001-s-0002", "mm-001-c-0001", "mm-001-c-0002"]
    assert list(units[0].to_dict().keys()) == [
        "unit_id", "doc_id", "doc_type", "doc_year", "url", "unit_kind", "char_start", "char_end", "text",
    ]
    body = extract_text(html, content_type="text/html", cfg=CFG)
    for unit in units:
        assert body[unit.char_start : unit.char_end] == unit.text
        assert unit.doc_id == "mm-001" and unit.doc_year == 2024 and unit.doc_type == "minutes"
    assert units[2].text == "Inflation remained elevated"
    assert units[3].text == "risks were balanced."
    again = parse_bytes(raw, html, CFG, content_type="text/html")
    assert again == units
    assert units_to_jsonl(again) == units_to_jsonl(units)
    assert len(units_to_jsonl(units).splitlines()) == 4


def test_parse_document_reads_cached_file_and_reports_missing(tmp_path):
    raw_path = tmp_path / "mm-001.html"
    raw_path.write_bytes(
        b"<html><body><div id='article'><p>Policy stayed restrictive. Risks were balanced.</p></div></body></html>"
    )
    raw = RawDoc(
        doc_id="mm-001", doc_type="minutes", doc_year=2024, url="https://example.test/x.htm",
        path=str(raw_path), status="ok",
    )
    units = parse_document(raw, CFG)
    sentences = [u.text for u in units if u.unit_kind == "sentence"]
    assert sentences == ["Policy stayed restrictive.", "Risks were balanced."]
    missing = RawDoc(
        doc_id="mm-002", doc_type="minutes", doc_year=2024, url="https://example.test/y.htm",
        path=str(tmp_path / "nope.html"), status="ok",
    )
    with pytest.raises(ParseError, match="raw file missing"):
        parse_document(missing, CFG)


# ------------------------------------------------------------------------- pdf
def test_pdf_extraction_units_and_broken_pdf_failure():
    pdf_bytes = _make_pdf(
        "The Committee decided to raise the target range by 25 basis points. "
        "Inflation remained elevated over the past year."
    )
    assert pdf_bytes.startswith(b"%PDF")
    text = extract_text(pdf_bytes, content_type="application/pdf", url="https://example.test/t.pdf", cfg=CFG)
    assert "raise the target range" in text and "Inflation remained elevated" in text
    raw = RawDoc(
        doc_id="pc-01", doc_type="press_conference", doc_year=2011, url="https://example.test/t.pdf", status="ok"
    )
    units = parse_bytes(raw, pdf_bytes, CFG)
    assert any(u.unit_kind == "sentence" and "25 basis points" in u.text for u in units)
    with pytest.raises(ParseError):
        extract_text(b"%PDF-1.4 not really a pdf", content_type="application/pdf", cfg=CFG)
    with pytest.raises(ParseError):
        extract_text(_make_pdf("tiny"), content_type="application/pdf", cfg=CFG)  # below pdf.min_chars


# --------------------------------------------------------------------- master
def test_master_loader_synthetic_xlsx_and_csv(tmp_path):
    master, specs = _make_master_dir(tmp_path)
    docs = load_master_documents(master, specs=specs)
    assert [d.doc_id for d in docs] == ["mm-001", "mm-002", "pc-01", "sp-0001", "sp-0002"]
    assert [d.doc_type for d in docs] == ["minutes", "minutes", "press_conference", "speech", "speech"]
    assert [d.doc_year for d in docs] == [1996, 1996, 2011, 1996, 1996]
    assert [d.url for d in docs] == [
        MASTER_BASE_URL + "/fomc/minutes/19960130.htm",
        MASTER_BASE_URL + "/fomc/minutes/19960326.htm",
        MASTER_BASE_URL + "/mediacenter/files/FOMCpresconf20110427.pdf",
        MASTER_BASE_URL + "/boarddocs/speeches/1996/19961219.htm",
        MASTER_BASE_URL + "/boarddocs/speeches/1996/19961206.htm",
    ]
    assert all(d.status == "pending" and d.path == "" for d in docs)

    # Wrong row count fails loudly.
    bad = (
        MasterSpec("mm.xlsx", "xlsx", "minutes", "mm", 3, 99, specs[0].sha256, "Url", "Year"),
    )
    with pytest.raises(ValueError, match="data rows"):
        load_master_documents(master, specs=bad)
    # Wrong sha256 fails loudly.
    wrong_sha = (
        MasterSpec("mm.xlsx", "xlsx", "minutes", "mm", 3, 2, "0" * 64, "Url", "Year"),
    )
    with pytest.raises(ValueError, match="sha256"):
        load_master_documents(master, specs=wrong_sha)
    # Missing file fails loudly.
    with pytest.raises(FileNotFoundError):
        load_master_documents(tmp_path / "nope", specs=specs)


@pytest.mark.skipif(
    not (ROOT / "data" / "master_files" / "master_speech_final.csv").is_file(),
    reason="master files are downloaded into gitignored data/ (absent in CI)",
)
def test_master_loader_real_files_if_present():
    docs = load_master_documents(ROOT / "data" / "master_files")
    assert len(docs) == 1327
    counts: dict[str, int] = {}
    for d in docs:
        counts[d.doc_type] = counts.get(d.doc_type, 0) + 1
    assert counts == {"minutes": 230, "press_conference": 63, "speech": 1034}
    assert docs[0].doc_id == "mm-001" and docs[229].doc_id == "mm-230"
    assert docs[230].doc_id == "pc-01" and docs[292].doc_id == "pc-63"
    assert docs[293].doc_id == "sp-0001" and docs[-1].doc_id == "sp-1034"
    assert all(d.url.startswith(MASTER_BASE_URL + "/") for d in docs)
    assert docs[230].url.endswith(".pdf")
    assert all(isinstance(d.doc_year, int) and 1990 <= d.doc_year <= 2026 for d in docs)


# ---------------------------------------------------------------------- fetch
def test_fetch_sources_caches_reuses_and_records_failures(tmp_path):
    master, specs = _make_master_dir(tmp_path)
    out = tmp_path / "raw"
    calls: list[str] = []

    def fake_fetch(url: str, timeout: float):
        calls.append(url)
        if url.endswith(".pdf"):
            return 200, "application/pdf", _make_pdf(
                "The Committee decided to raise the target range by 25 basis points."
            )
        if "19960326" in url:
            return 404, "text/html", b""
        return 200, "text/html", b"<html><body><p>Synthetic page.</p></body></html>"

    sleeps: list[float] = []
    first = fetch_sources(
        master, out, rate_per_s=2.0, fetch_fn=fake_fetch, sleep_fn=sleeps.append, specs=specs,
        max_retries=2, backoff_s=0.5,
    )
    assert [r.status for r in first] == ["ok", "failed", "ok", "ok", "ok"]
    assert first[1].error == "HTTP 404" and first[1].path == ""
    assert len(calls) == 5  # permanent 404 is not retried
    assert (out / "mm-001.html").is_file()
    assert (out / "pc-01.pdf").is_file()
    manifest = json.loads((out / "fetch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["ok"] == 4 and manifest["counts"]["failed"] == 1
    assert [d["doc_id"] for d in manifest["docs"]] == ["mm-001", "mm-002", "pc-01", "sp-0001", "sp-0002"]
    assert manifest["docs"][1]["status"] == "failed"

    # Second run: every cached file is reused without network; the failed one retries.
    calls.clear()
    sleeps.clear()

    def fake_fetch_2(url: str, timeout: float):
        calls.append(url)
        return 200, "text/html", b"<html><body><p>Recovered page.</p></body></html>"

    second = fetch_sources(master, out, rate_per_s=2.0, fetch_fn=fake_fetch_2, sleep_fn=sleeps.append, specs=specs)
    assert [r.status for r in second] == ["cached", "ok", "cached", "cached", "cached"]
    assert calls == [MASTER_BASE_URL + "/fomc/minutes/19960326.htm"]
    assert second[0].sha256 == first[0].sha256
    assert (out / "mm-002.html").read_bytes().startswith(b"<html>")


def test_fetch_sources_retries_transient_errors_with_backoff(tmp_path):
    master, specs = _make_master_dir(tmp_path)
    out = tmp_path / "raw"
    calls = {"n": 0}

    def flaky(url: str, timeout: float):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        if calls["n"] == 2:
            return 503, "text/html", b""
        return 200, "text/html", b"<html><body><p>OK.</p></body></html>"

    sleeps: list[float] = []
    records = fetch_sources(
        master, out, rate_per_s=0.0, limit=1, fetch_fn=flaky, sleep_fn=sleeps.append, specs=specs,
        max_retries=3, backoff_s=0.25,
    )
    assert len(records) == 1 and records[0].status == "ok"
    assert calls["n"] == 3
    assert sleeps == [0.25, 0.5]


def test_fetch_sources_throttles_and_ensure_master_files(tmp_path):
    master, specs = _make_master_dir(tmp_path)
    out = tmp_path / "raw"
    sleeps: list[float] = []

    def ok_fetch(url: str, timeout: float):
        return 200, "text/html", b"<html><body><p>OK.</p></body></html>"

    fetch_sources(master, out, rate_per_s=1.0, limit=2, fetch_fn=ok_fetch, sleep_fn=sleeps.append, specs=specs)
    assert len(sleeps) == 1 and 0.5 < sleeps[0] <= 1.0

    # ensure_master_files downloads missing files and verifies sha256.
    target = tmp_path / "masters2"
    payloads = {
        "mm.xlsx": (master / "mm.xlsx").read_bytes(),
        "pc.xlsx": (master / "pc.xlsx").read_bytes(),
        "sp.csv": (master / "sp.csv").read_bytes(),
    }

    def raw_fetch(url: str, timeout: float):
        name = url.rsplit("/", 1)[-1]
        return 200, "application/octet-stream", payloads[name]

    paths = ensure_master_files(target, specs=specs, fetch_fn=raw_fetch)
    assert len(paths) == 3 and all(p.is_file() for p in paths)

    def bad_fetch(url: str, timeout: float):
        return 200, "application/octet-stream", b"corrupted"

    with pytest.raises(RuntimeError, match="sha256"):
        ensure_master_files(tmp_path / "masters3", specs=specs, fetch_fn=bad_fetch)


# ----------------------------------------------------------------- build CLI
def test_parse_corpus_writes_units_manifest_and_lists_failures(tmp_path):
    bc = _load_build_corpus()
    raw_dir = tmp_path / "raw"
    parsed_dir = tmp_path / "parsed"
    raw_dir.mkdir()
    good = raw_dir / "mm-001.html"
    good.write_bytes(
        b"<html><body><div id='article'><p>Inflation remained elevated; risks were balanced. "
        b"Members agreed that policy should stay restrictive.</p></div></body></html>"
    )
    broken = raw_dir / "mm-002.html"
    broken.write_bytes(b"<html><body><script>no text()</script></body></html>")
    records = [
        RawDoc("mm-001", "minutes", 2024, "https://example.test/mm-001.htm", path=str(good), status="ok"),
        RawDoc("mm-002", "minutes", 2024, "https://example.test/mm-002.htm", path=str(broken), status="ok"),
        RawDoc("mm-003", "minutes", 2024, "https://example.test/mm-003.htm", status="failed", error="HTTP 404"),
    ]
    summary = bc.parse_corpus(records, parsed_dir, CFG, config_path=ROOT / "configs" / "parser.yaml")
    assert summary["n_docs"] == 3
    assert summary["fetch"]["ok"] == 2 and summary["fetch"]["failed"] == 1
    assert summary["parsed_docs"] == 1 and summary["parse_failed"] == 1
    assert summary["units"]["total"] == 4
    assert summary["units"]["sentence"] == 2 and summary["units"]["clause"] == 2
    assert summary["per_type"]["minutes"]["parsed"] == 1
    assert [f["doc_id"] for f in summary["failures"]["fetch"]] == ["mm-003"]
    assert [f["doc_id"] for f in summary["failures"]["parse"]] == ["mm-002"]
    assert "no text extracted" in summary["failures"]["parse"][0]["error"]

    unit_file = parsed_dir / "mm-001.jsonl"
    assert unit_file.is_file() and len(unit_file.read_text(encoding="utf-8").splitlines()) == 4
    first_bytes = unit_file.read_bytes()
    manifest = json.loads((parsed_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parser_ver"] == "fedparse-1.0"
    assert manifest["units"]["total"] == 4
    assert not (parsed_dir / "mm-002.jsonl").exists()
    entry = next(d for d in manifest["docs"] if d["doc_id"] == "mm-001")
    assert entry["n_sentences"] == 2 and entry["n_clauses"] == 2
    assert entry["units_sha256"] == hashlib.sha256(first_bytes).hexdigest()

    # Rerun: the valid document is served from the parse cache with identical bytes.
    summary2 = bc.parse_corpus(records, parsed_dir, CFG)
    assert summary2["parsed_docs"] == 0 and summary2["parse_cached"] == 1 and summary2["parse_failed"] == 1
    assert unit_file.read_bytes() == first_bytes

    # byte-identical re-parse from scratch in a fresh directory
    fresh = tmp_path / "parsed_fresh"
    bc.parse_corpus(records, fresh, CFG)
    assert (fresh / "mm-001.jsonl").read_bytes() == first_bytes


def test_build_corpus_cli_help():
    script = ROOT / "scripts" / "build_corpus.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--master-dir", "--raw-dir", "--parsed-dir", "--rate", "--limit", "--parse-only", "--download-master"):
        assert flag in proc.stdout


def test_parse_only_mode_uses_cached_raw_files(tmp_path, monkeypatch, capsys):
    bc = _load_build_corpus()
    master, specs = _make_master_dir(tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    # Provide raw files for two of the five synthetic documents and no fetch manifest.
    (raw_dir / "mm-001.html").write_bytes(
        b"<html><body><div id='article'><p>Policy stayed restrictive.</p></div></body></html>"
    )
    (raw_dir / "sp-0002.html").write_bytes(
        b"<html><body><div id='article'><p>Risks were balanced.</p></div></body></html>"
    )
    monkeypatch.setattr(bc, "MASTER_SPECS", specs)
    monkeypatch.setattr(bc, "load_master_documents", lambda d: load_master_documents(d, specs=specs))
    code = bc.main(
        [
            "--master-dir", str(master),
            "--raw-dir", str(raw_dir),
            "--parsed-dir", str(tmp_path / "parsed"),
            "--config", str(ROOT / "configs" / "parser.yaml"),
            "--parse-only",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "parsed=2" in out and "docs=2" in out


def test_parser_yaml_master_pins_match_code():
    """configs/parser.yaml and fetch_sources.MASTER_SPECS must not drift apart."""
    cfg = load_parser_config(ROOT / "configs" / "parser.yaml")
    mf = cfg["master_files"]
    assert mf["total_rows"] == 1327 == sum(spec.expected_rows for spec in MASTER_SPECS)
    assert mf["commit"] == "98646987452b326507479cf641571b33814bb73f"
    yaml_files = {entry["name"]: entry for entry in mf["files"]}
    assert set(yaml_files) == {spec.name for spec in MASTER_SPECS}
    for spec in MASTER_SPECS:
        entry = yaml_files[spec.name]
        assert entry["sha256"] == spec.sha256
        assert entry["expected_rows"] == spec.expected_rows
        assert entry["kind"] == spec.kind and entry["doc_type"] == spec.doc_type
        assert entry["prefix"] == spec.prefix and entry["digits"] == spec.digits
        assert entry["url_column"] == spec.url_column and entry["year_column"] == spec.year_column
    assert cfg["tau_primary"] == 0.90 and cfg["tau_sweep"] == [0.80, 0.90, 0.95]
