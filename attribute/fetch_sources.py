"""Part B source list and polite, resumable fetcher for Federal Reserve documents.

Contract: docs/DESIGN.md §2, §4.7, §5; planning artifact 04 §3–§4.

The master files pin the 1,327 public Federal Reserve documents in the corpus:
230 meeting minutes, 63 press-conference transcripts and 1,034 speeches. They
come from the public GitHub repository `gtfintechlab/fomc-hawkish-dovish` at one
pinned commit. Raw document bytes are cached under a gitignored directory
(default `cache/raw_fed/`) and are never written to tracked paths.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

USER_AGENT = "finprompt-downloader/1.0 (+https://github.com/Tanay-bot/FinPrompt)"
MASTER_BASE_URL = "https://www.federalreserve.gov"
MASTER_REPO = "gtfintechlab/fomc-hawkish-dovish"
MASTER_COMMIT = "98646987452b326507479cf641571b33814bb73f"
MASTER_RAW_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/"
    "98646987452b326507479cf641571b33814bb73f/data/master_files/{name}"
)
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_S = 1.0
MAX_BACKOFF_S = 30.0

_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_NS_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


@dataclass(frozen=True)
class MasterSpec:
    """One master file: where the rows come from and how documents are named."""

    name: str
    kind: str  # "xlsx" | "csv"
    doc_type: str
    prefix: str
    digits: int
    expected_rows: int
    sha256: str
    url_column: str = "Url"
    year_column: str = "Year"


MASTER_SPECS: tuple[MasterSpec, ...] = (
    MasterSpec(
        name="master_mm_final_Oct_2024.xlsx",
        kind="xlsx",
        doc_type="minutes",
        prefix="mm",
        digits=3,
        expected_rows=230,
        sha256="8c861fbed6caff6f4c9f202e5f1429fd0329254b7d847dbe1b6fd60f4ee08324",
        url_column="Url",
        year_column="Year",
    ),
    MasterSpec(
        name="master_pc_final.xlsx",
        kind="xlsx",
        doc_type="press_conference",
        prefix="pc",
        digits=2,
        expected_rows=63,
        sha256="1ae1fa114ea5104d356bda8f9a36b2616f1b903c8beafa63f7a6fe40afdaf930",
        # The master Url column is a short HTML briefing page; the transcript PDF
        # is the document that carries the text.
        url_column="TranscriptUrl",
        year_column="Year",
    ),
    MasterSpec(
        name="master_speech_final.csv",
        kind="csv",
        doc_type="speech",
        prefix="sp",
        digits=4,
        expected_rows=1034,
        sha256="8568030ef4ae83cf1abd4ed365c0d8380adba7e3f73b7adc3a4a6bfeff0fdf8a",
        url_column="Url",
        year_column="Date",
    ),
)
EXPECTED_TOTAL_DOCS = sum(spec.expected_rows for spec in MASTER_SPECS)  # 1,327


@dataclass
class RawDoc:
    """One source document: master-file metadata plus fetch status.

    DESIGN §4.7 names both `RawDoc` (input to the parser) and `FetchRecord`
    (output of `fetch_sources`); they are the same record type.
    """

    doc_id: str
    doc_type: str
    doc_year: int
    url: str
    fetched_utc: str = ""
    sha256: str = ""
    path: str = ""
    status: str = "pending"  # pending | ok | cached | failed
    http_status: int | None = None
    content_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FetchRecord = RawDoc


# --------------------------------------------------------------------- helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path: str | Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def master_raw_url(name: str) -> str:
    return MASTER_RAW_URL_TEMPLATE.format(name=name)


def build_doc_url(path_or_url: str) -> str:
    value = path_or_url.strip()
    if value.startswith(("http://", "https://")):
        return value
    return MASTER_BASE_URL.rstrip("/") + "/" + value.lstrip("/")


def raw_doc_from_dict(data: dict[str, Any]) -> RawDoc:
    known = {f.name for f in fields(RawDoc)}
    return RawDoc(**{k: v for k, v in data.items() if k in known})


# ------------------------------------------------------------------ xlsx/csv
def _col_index(cell_ref: str) -> int:
    match = re.match(r"([A-Za-z]+)", cell_ref or "")
    if not match:
        return 0
    idx = 0
    for ch in match.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _first_sheet_path(zf: zipfile.ZipFile) -> str:
    names = set(zf.namelist())
    try:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        first = next(wb.iter(_NS_MAIN + "sheet"))
        rel_id = first.get(_NS_REL + "id")
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for rel in rels.iter(_NS_PKG_REL + "Relationship"):
            if rel.get("Id") == rel_id:
                target = (rel.get("Target") or "").lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                if target in names:
                    return target
    except (KeyError, StopIteration, ET.ParseError):
        pass
    sheets = sorted(n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
    if not sheets:
        raise ValueError("xlsx has no worksheet")
    return sheets[0]


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    out: list[str] = []
    for si in root.iter(_NS_MAIN + "si"):
        out.append("".join(t.text or "" for t in si.iter(_NS_MAIN + "t")))
    return out


def _cell_value(cell: ET.Element, shared: list[str]) -> str:
    ctype = cell.get("t") or ""
    if ctype == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(_NS_MAIN + "t"))
    value_el = cell.find(_NS_MAIN + "v")
    if value_el is None or value_el.text is None:
        return ""
    raw = value_el.text
    if ctype == "s":
        try:
            return shared[int(raw)]
        except (ValueError, IndexError):
            return ""
    if ctype == "b":
        return "TRUE" if raw.strip() == "1" else "FALSE"
    return raw


def read_xlsx_rows(path: str | Path) -> list[list[str]]:
    """Read the first worksheet with the standard library only (no openpyxl)."""
    with zipfile.ZipFile(path) as zf:
        sheet_path = _first_sheet_path(zf)
        shared = _read_shared_strings(zf)
        root = ET.fromstring(zf.read(sheet_path))
    rows: list[list[str]] = []
    for row_el in root.iter(_NS_MAIN + "row"):
        cells: dict[int, str] = {}
        next_col = 0
        for cell in row_el.findall(_NS_MAIN + "c"):
            ref = cell.get("r") or ""
            col = _col_index(ref) if ref else next_col
            cells[col] = _cell_value(cell, shared)
            next_col = col + 1
        if not cells:
            continue
        width = max(cells) + 1
        row = [cells.get(i, "") for i in range(width)]
        if any(v.strip() for v in row):
            rows.append(row)
    return rows


def read_csv_rows(path: str | Path) -> list[list[str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [list(r) for r in csv.reader(fh)]
    return [r for r in rows if any(v.strip() for v in r)]


def read_table_rows(path: str | Path, kind: str) -> list[list[str]]:
    if kind == "xlsx":
        return read_xlsx_rows(path)
    if kind == "csv":
        return read_csv_rows(path)
    raise ValueError(f"unsupported master file kind: {kind!r}")


def _parse_year(raw: str, doc_type: str, doc_id: str) -> int:
    text = str(raw).strip()
    if doc_type == "speech":
        years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
        if not years:
            raise ValueError(f"{doc_id}: cannot parse year from {raw!r}")
        return int(years[-1])
    try:
        return int(float(text))
    except ValueError as exc:
        raise ValueError(f"{doc_id}: invalid year value {raw!r}") from exc


# ------------------------------------------------------------------ master io
def load_master_documents(
    master_dir: str | Path,
    specs: Sequence[MasterSpec] = MASTER_SPECS,
) -> list[RawDoc]:
    """Read the three master files and return the ordered 1,327-document list."""
    base = Path(master_dir)
    docs: list[RawDoc] = []
    for spec in specs:
        path = base / spec.name
        if not path.is_file():
            raise FileNotFoundError(
                f"master file missing: {path} (run `python scripts/build_corpus.py --download-master`)"
            )
        if spec.sha256:
            digest = sha256_path(path)
            if digest != spec.sha256:
                raise ValueError(f"master file {spec.name}: sha256 {digest} != pinned {spec.sha256}")
        rows = read_table_rows(path, spec.kind)
        if not rows:
            raise ValueError(f"master file {spec.name} is empty")
        header = [h.strip() for h in rows[0]]
        index = {name: i for i, name in enumerate(header)}
        for needed in (spec.url_column, spec.year_column):
            if needed not in index:
                raise ValueError(f"master file {spec.name}: missing column {needed!r} (have {header})")
        data_rows = rows[1:]
        if len(data_rows) != spec.expected_rows:
            raise ValueError(
                f"master file {spec.name}: {len(data_rows)} data rows != expected {spec.expected_rows}"
            )
        for pos, row in enumerate(data_rows, start=1):
            if len(row) < len(header):
                row = row + [""] * (len(header) - len(row))
            doc_id = f"{spec.prefix}-{pos:0{spec.digits}d}"
            raw_url = row[index[spec.url_column]].strip()
            if not raw_url:
                raise ValueError(f"master file {spec.name}: row {pos} has an empty URL")
            doc_year = _parse_year(row[index[spec.year_column]], spec.doc_type, doc_id)
            docs.append(
                RawDoc(
                    doc_id=doc_id,
                    doc_type=spec.doc_type,
                    doc_year=doc_year,
                    url=build_doc_url(raw_url),
                )
            )
    if tuple(specs) == MASTER_SPECS and len(docs) != EXPECTED_TOTAL_DOCS:
        raise ValueError(f"expected {EXPECTED_TOTAL_DOCS} master documents, got {len(docs)}")
    return docs


# -------------------------------------------------------------------- network
def _http_get(
    url: str,
    timeout: float = DEFAULT_TIMEOUT_S,
    user_agent: str = USER_AGENT,
) -> tuple[int, str, bytes]:
    """GET one URL. Returns (status, content_type, body); HTTP errors are returned."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            ctype = resp.headers.get("Content-Type") or ""
            return status, str(ctype), resp.read()
    except urllib.error.HTTPError as exc:
        ctype = (exc.headers.get("Content-Type") if exc.headers else "") or ""
        return int(exc.code), str(ctype), b""


FetchFn = Callable[[str, float], tuple[int, str, bytes]]


def ensure_master_files(
    master_dir: str | Path,
    specs: Sequence[MasterSpec] = MASTER_SPECS,
    *,
    force: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
    fetch_fn: FetchFn | None = None,
) -> list[Path]:
    """Download missing master files from the pinned commit; verify sha256."""
    base = Path(master_dir)
    base.mkdir(parents=True, exist_ok=True)
    getter = fetch_fn or _http_get
    paths: list[Path] = []
    for spec in specs:
        target = base / spec.name
        if target.is_file() and not force and (not spec.sha256 or sha256_path(target) == spec.sha256):
            paths.append(target)
            continue
        url = master_raw_url(spec.name)
        status, _ctype, data = getter(url, timeout)
        if status != 200 or not data:
            raise RuntimeError(f"download failed for {spec.name}: HTTP {status}")
        digest = sha256_bytes(data)
        if spec.sha256 and digest != spec.sha256:
            raise RuntimeError(f"{spec.name}: downloaded sha256 {digest} != pinned {spec.sha256}")
        write_atomic(target, data)
        paths.append(target)
    return paths


class _Throttle:
    def __init__(
        self,
        rate_per_s: float,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval = (1.0 / float(rate_per_s)) if rate_per_s and rate_per_s > 0 else 0.0
        self._sleep = sleep_fn
        self._clock = clock
        self._next = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        now = self._clock()
        delay = self._next - now
        if delay > 0:
            self._sleep(delay)
        self._next = self._clock() + self.interval


def _doc_extension(url: str) -> str:
    path = url.split("?", 1)[0].split("#", 1)[0].lower()
    return ".pdf" if path.endswith(".pdf") else ".html"


def load_fetch_manifest(path: str | Path) -> list[RawDoc]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [raw_doc_from_dict(item) for item in data.get("docs", [])]


def _fetch_with_retries(
    url: str,
    *,
    fetch_fn: FetchFn,
    throttle: _Throttle,
    timeout: float,
    max_retries: int,
    backoff_s: float,
    sleep_fn: Callable[[float], None],
) -> tuple[int | None, str, bytes, str | None]:
    status_code: int | None = None
    ctype = ""
    error: str | None = None
    for attempt in range(max_retries + 1):
        throttle.wait()
        try:
            code, content_type, data = fetch_fn(url, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            status_code = None
            ctype = ""
            error = f"{type(exc).__name__}: {exc}"
        else:
            status_code = int(code)
            ctype = content_type or ""
            if status_code == 200 and data:
                return status_code, ctype, data, None
            error = f"HTTP {status_code}" if status_code != 200 else "HTTP 200: empty body"
            if 400 <= status_code < 500 and status_code != 429:
                return status_code, ctype, b"", error
        if attempt < max_retries:
            sleep_fn(min(backoff_s * (2**attempt), MAX_BACKOFF_S))
    return status_code, ctype, b"", error or "fetch failed"


def fetch_sources(
    master_dir: str | Path,
    out_dir: str | Path,
    rate_per_s: float = 1.0,
    *,
    limit: int | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_s: float = DEFAULT_BACKOFF_S,
    fetch_fn: FetchFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    specs: Sequence[MasterSpec] = MASTER_SPECS,
    manifest_every: int = 25,
) -> list[RawDoc]:
    """Fetch every master document once into `out_dir`; resumable and polite.

    Existing cached files whose sha256 matches the fetch manifest are reused
    without a network request. Failures are recorded with a reason and returned,
    never dropped.
    """
    master_path = Path(master_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "fetch_manifest.json"
    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            for item in json.loads(manifest_path.read_text(encoding="utf-8")).get("docs", []):
                if isinstance(item, dict) and item.get("doc_id"):
                    existing[item["doc_id"]] = item
        except (json.JSONDecodeError, OSError):
            existing = {}

    masters = load_master_documents(master_path, specs=specs)
    if limit is not None:
        masters = masters[: max(0, int(limit))]

    getter = fetch_fn or _http_get
    throttle = _Throttle(rate_per_s, sleep_fn=sleep_fn)
    results: list[RawDoc] = []

    def _write_fetch_manifest() -> None:
        docs = list(existing.values())
        counts = {"ok": 0, "cached": 0, "failed": 0, "pending": 0}
        for item in docs:
            key = str(item.get("status") or "pending")
            counts[key] = counts.get(key, 0) + 1
        manifest = {
            "schema_version": "1.0",
            "generated_utc": utc_now(),
            "user_agent": USER_AGENT,
            "rate_per_s": float(rate_per_s),
            "base_url": MASTER_BASE_URL,
            "counts": counts,
            "docs": docs,
        }
        write_atomic(manifest_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    for pos, base_doc in enumerate(masters, start=1):
        ext = _doc_extension(base_doc.url)
        raw_path = out / f"{base_doc.doc_id}{ext}"
        prior = existing.get(base_doc.doc_id) or {}
        if raw_path.is_file() and prior.get("sha256") and sha256_path(raw_path) == prior["sha256"]:
            rec = RawDoc(
                doc_id=base_doc.doc_id,
                doc_type=base_doc.doc_type,
                doc_year=base_doc.doc_year,
                url=base_doc.url,
                fetched_utc=str(prior.get("fetched_utc") or ""),
                sha256=str(prior["sha256"]),
                path=str(raw_path),
                status="cached",
                http_status=prior.get("http_status"),
                content_type=prior.get("content_type"),
                error=None,
            )
        else:
            status_code, ctype, data, error = _fetch_with_retries(
                base_doc.url,
                fetch_fn=getter,
                throttle=throttle,
                timeout=timeout,
                max_retries=max_retries,
                backoff_s=backoff_s,
                sleep_fn=sleep_fn,
            )
            if error is None and data:
                digest = sha256_bytes(data)
                write_atomic(raw_path, data)
                rec = RawDoc(
                    doc_id=base_doc.doc_id,
                    doc_type=base_doc.doc_type,
                    doc_year=base_doc.doc_year,
                    url=base_doc.url,
                    fetched_utc=utc_now(),
                    sha256=digest,
                    path=str(raw_path),
                    status="ok",
                    http_status=status_code,
                    content_type=ctype or None,
                    error=None,
                )
            else:
                rec = RawDoc(
                    doc_id=base_doc.doc_id,
                    doc_type=base_doc.doc_type,
                    doc_year=base_doc.doc_year,
                    url=base_doc.url,
                    fetched_utc=utc_now(),
                    sha256="",
                    path="",
                    status="failed",
                    http_status=status_code,
                    content_type=ctype or None,
                    error=error,
                )
        existing[rec.doc_id] = rec.to_dict()
        results.append(rec)
        if manifest_every and pos % manifest_every == 0:
            _write_fetch_manifest()

    _write_fetch_manifest()
    return results
