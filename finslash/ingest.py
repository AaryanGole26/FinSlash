"""Read any file into raw tables, then into the canonical applicant table.

Files are identified by their content, not their extension. Nothing is executed:
pickles and macros are refused or ignored, XML entities are never expanded, and
archives have size limits.
"""
from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import lzma
import re
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass, field
from email import message_from_bytes, policy as email_policy
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S

MAX_UNPACKED = 200 * 1024 * 1024
MAX_MEMBERS = 200
MAX_PDF_PAGES = 60
MAX_ROWS = 50_000


class IngestError(ValueError):
    """A file could not be read; the message is safe to show to the user."""


@dataclass
class RawTable:
    df: pd.DataFrame
    source: str
    how: str  # human description of how it was read


@dataclass
class Intake:
    applicants: pd.DataFrame
    mapping: pd.DataFrame  # source, column, field, confidence
    notes: list[str] = field(default_factory=list)  # conversions applied
    issues: pd.DataFrame = field(default_factory=pd.DataFrame)  # loan_id, field, problem
    read_as: list[str] = field(default_factory=list)


# ------------------------------------------------------------- table shaping
def _header_score(values) -> int:
    return sum(1 for v in values if isinstance(v, str) and S.match_header(v)[0])


def shape_grid(grid: pd.DataFrame) -> pd.DataFrame | None:
    """Turn a header-less grid into a table: finds the header row wherever it is,
    and flips sheets that list fields down the side."""
    g = grid.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if g.empty:
        return None
    top = min(len(g), 25)
    rows = [_header_score(g.iloc[i].tolist()) for i in range(top)]
    best = int(np.argmax(rows))
    side = _header_score(g.iloc[:, 0].tolist())
    if side >= 3 and side > rows[best]:
        body = g.iloc[:, 1:].T
        body.columns = [str(v).strip().rstrip(":") for v in g.iloc[:, 0]]
        body = body.loc[:, [bool(c) and c != "nan" for c in body.columns]]
        return body.dropna(how="all").reset_index(drop=True)
    if rows[best] < 2:
        return None
    header = [str(v).strip() if not S.is_null(v) else f"column {j + 1}" for j, v in enumerate(g.iloc[best])]
    body = g.iloc[best + 1:].copy()
    body.columns = header
    # Drop repeated page headers and total rows.
    repeated = body.apply(lambda r: [str(x).strip() for x in r] == header, axis=1) if len(body) else []
    body = body[~np.asarray(repeated, dtype=bool)] if len(body) else body
    first = body.iloc[:, 0].astype(str).str.strip().str.lower()
    body = body[~first.isin(["total", "grand total", "subtotal"])]
    return body.dropna(how="all").reset_index(drop=True)


# ------------------------------------------------------------- free text
_VALUE = {
    "money": r"(?:rs\.?|inr|₹|\$|€|£)?\s*(\(?-?\d[\d,.]*\)?\s*(?:crores?|cr|lakhs?|lacs?|lpa|l|k|thousand|million|mn)?\b"
             r"(?:\s*(?:per annum|p\.?a\.?|per month|p\.?m\.?|/\s?(?:month|year|yr|mo)|annually|monthly|yearly))?|nil\b)",
    "months": r"(\d[\d.]*\s*(?:years?|yrs?|months?|mths?)?(?:\s*(?:and\s*)?\d+\s*(?:months?|mths?))?)",
    "years": r"(\d[\d.]*\s*(?:years?|yrs?|months?|mths?)?)",
    "number": r"(\d+\+?|nil\b|none\b|zero\b)", "score": r"(-?\d{1,3}\b)", "percent": r"(\d[\d.]*\s*%?)", "rate": r"(\d[\d.]*\s*%?)",
    "date": r"(\d{1,4}[-/. ]\w{1,9}[-/. ]\d{1,4})",
    "flag": r"(yes|no|true|false|married|single|unmarried|divorced|widowed|clear|not clear|disputed|pending|complete[d]?|verified|done|y|n)\b",
    "history": r"(good|bad|clean|poor|clear|default(?:ed)?|excellent|1(?:\.0)?|0(?:\.0)?|yes|no)\b",
}
_GLUE = r"\s*(?:\((?:[^)]{0,30})\))?\s*(?:is|are|was|of|:|=|-|–|\||\.{2,}|\s)*\s*"


def parse_text(text: str) -> pd.DataFrame | None:
    """Pull applicants out of forms, letters, emails and OCR text."""
    records, cur = [], {}
    pats = []
    for f in S.FIELDS:
        for a in {*f.aliases, f.label.lower()}:
            if a == "name":
                lead = r"(?:^\s*[-*•]?\s*|\bmy )"
            elif a in {"id", "rate", "area", "amount", "term", "name", "product", "mail", "pan", "experience", "insurance", "borrower"}:
                lead = r"^\s*[-*•]?\s*"  # short words only count at the start of a line
            else:
                lead = r"(?<![a-z])"
            pats.append((len(a), f, lead + re.sub(r"\\? ", r"[\\s_-]*", re.escape(a)) + r"(?![a-z])"))
    pats.sort(key=lambda p: -p[0])
    for line in text.splitlines():
        low = line.replace("\t", "  ")
        if not low.strip():
            continue
        taken: list[tuple[int, int]] = []
        found = []
        for _, f, pat in pats:
            if f.kind in _VALUE:
                val = _VALUE[f.kind]
            elif f.kind == "choice":
                val = r"([A-Za-z][A-Za-z -]{1,24})"
            else:
                val = r"([^,;|]{2,80}?)(?=\s{2,}|[,;|]|$)"
            sep = _GLUE if f.kind not in ("text", "choice") else r"\s*(?:is\s+|[:=|–-]+\s*|\s{2,})"
            m = re.search(pat + sep + val, low, re.I)
            if not m or any(a < m.end(1) and m.start() < b for a, b in taken):
                continue
            v = m.group(1).strip()
            if f.key == "name":
                v = re.split(r"(?<=\w{3})\.\s", v)[0].rstrip(". ")
            if f.kind == "choice":
                w = v.split("  ")[0].split()
                v = next((" ".join(w[:k]) for k in range(len(w), 0, -1) if S.parse_choice(" ".join(w[:k]), f.choices)), None)
                if v is None:
                    continue
            label = low[m.start():m.start(1)]
            if f.kind == "money" and S._ANNUAL.search(label) and not S._MONTHLY.search(v):
                v = f"{v} per annum"
            taken.append((m.start(), m.start(1) + len(v) if f.kind == "choice" else m.end(1)))
            found.append((m.start(), f.key, v))
        for _, key, v in sorted(found):
            if key in cur and key in ("loan_id", "name") and len(cur) >= 3:
                records.append(cur)
                cur = {}
            cur.setdefault(key, v)
    if cur:
        records.append(cur)
    records = [r for r in records if len(r) >= 3 or {"income", "loan_amount"} <= r.keys()]
    return pd.DataFrame(records).rename(columns={k: S.BY_KEY[k].label for k in S.KEYS}) if records else None


def _decode(b: bytes) -> str:
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    raise IngestError("The text encoding could not be recognised.")


# ------------------------------------------------------------- format readers
def _json_tables(obj, src) -> list[RawTable]:
    if isinstance(obj, dict):
        lists = [(k, v) for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if lists:
            return [RawTable(pd.json_normalize(v), f"{src} › {k}", "JSON") for k, v in lists]
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals) and len({frozenset(v) for v in vals}) == 1:
            df = pd.json_normalize(vals)  # {"LP001": {...}, "LP002": {...}}
            df.insert(0, "loan id", list(obj))
            return [RawTable(df, src, "JSON, keyed by application")]
        if vals and all(isinstance(v, list) for v in vals) and len({len(v) for v in vals}) == 1:
            return [RawTable(pd.DataFrame(obj), src, "JSON, by column")]
        return [RawTable(pd.json_normalize(obj), src, "JSON, one application")]
    if isinstance(obj, list) and obj:
        if isinstance(obj[0], dict):
            return [RawTable(pd.json_normalize(obj), src, "JSON")]
        if isinstance(obj[0], list):
            df = shape_grid(pd.DataFrame(obj))
            return [RawTable(df, src, "JSON rows")] if df is not None else []
    return []


def _xml_tables(b: bytes, src) -> list[RawTable]:
    from lxml import etree
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
    root = etree.fromstring(b, parser)

    def flat(el, prefix=""):
        out = {f"{prefix}{k}": v for k, v in el.attrib.items()}
        for ch in el:
            if not isinstance(ch.tag, str):
                continue
            tag = etree.QName(ch).localname
            if len(ch):
                out.update(flat(ch, f"{prefix}{tag}."))
            else:
                out[prefix + tag] = ch.text
                out.update({f"{prefix}{tag}.{k}": v for k, v in ch.attrib.items()})
        return out

    best: tuple[int, list] = (0, [flat(root)])
    for el in root.iter():
        kids = [c for c in el if isinstance(c.tag, str) and (len(c) or len(c.attrib) > 1)]
        if len(kids) > best[0] and len({c.tag for c in kids}) == 1:
            best = (len(kids), [flat(c) for c in kids])
    return [RawTable(pd.DataFrame(best[1]), src, "XML")]


def _html_tables(text: str, src) -> list[RawTable]:
    from lxml import html
    doc = html.fromstring(text)
    out = []
    for i, t in enumerate(doc.iter("table")):
        rows = [[" ".join(c.text_content().split()) or None for c in r.iter("td", "th")] for r in t.iter("tr")]
        df = shape_grid(pd.DataFrame([r for r in rows if r]))
        if df is not None:
            out.append(RawTable(df, f"{src} › table {i + 1}", "HTML table"))
    if not out:
        df = parse_text("\n".join(t.strip() for t in doc.itertext() if t.strip()))
        out = [RawTable(df, src, "web page text")] if df is not None else []
    return out


def _delimited(text: str, src) -> list[RawTable]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    sample = lines[:40]
    best, sep = 0.0, None
    for d in [",", "\t", ";", "|", "^", "~"]:
        try:
            counts = [len(r) for r in csv.reader(sample, delimiter=d)]
        except csv.Error:
            continue
        mode = max(set(counts), key=counts.count)
        score = mode * counts.count(mode) / len(counts)
        if mode > 1 and score > best:
            best, sep = score, d
    if sep:
        rows = list(csv.reader(io.StringIO(text), delimiter=sep))
        rows = [[(c.strip() or None) for c in r] for r in rows if not (sep == "|" and set("".join(r)) <= set("-: "))]
        df = shape_grid(pd.DataFrame(rows))
        if df is not None:
            name = {",": "comma", "\t": "tab", ";": "semicolon", "|": "pipe"}.get(sep, repr(sep))
            return [RawTable(df, src, f"{name}-separated text")]
    if len(sample) > 2 and all(re.search(r"\S\s{2,}\S", ln) for ln in sample[:3]):
        rows = [re.split(r"\s{2,}", ln.strip()) for ln in lines]
        df = shape_grid(pd.DataFrame(rows))
        if df is not None:
            return [RawTable(df, src, "column-aligned text")]
    return []


def _text(text: str, src) -> list[RawTable]:
    s = text.lstrip("\ufeff \r\n\t")
    if s.startswith("{\\rtf"):
        from striprtf.striprtf import rtf_to_text
        return _text(rtf_to_text(s), src)
    if s[:1] in "[{":
        try:
            return _json_tables(json.loads(s), src)
        except json.JSONDecodeError:
            try:
                rows = [json.loads(ln) for ln in s.splitlines() if ln.strip()]
                return [RawTable(pd.json_normalize(rows), src, "JSON lines")]
            except json.JSONDecodeError as e:
                raise IngestError(f"This looks like JSON but is broken at line {e.lineno}: {e.msg}.") from None
    head = s[:600].lower()
    if "<html" in head or "<!doctype html" in head or "<table" in head:
        return _html_tables(s, src)
    if s.startswith("<"):
        from lxml import etree
        try:
            return _xml_tables(s.encode(), src)
        except etree.XMLSyntaxError as e:
            raise IngestError(f"This looks like XML but is broken: {e.msg}") from None
    out = _delimited(s, src)
    if out:
        return out
    if src.lower().endswith((".yaml", ".yml")) or s.startswith("---"):
        import yaml
        try:
            got = _json_tables(yaml.safe_load(s), src)
            if got:
                return [RawTable(t.df, t.source, "YAML") for t in got]
        except yaml.YAMLError:
            pass
    df = parse_text(s)
    return [RawTable(df, src, "form or letter text")] if df is not None else []


def _ocr(img) -> str:
    try:
        import pytesseract
        from PIL import ImageOps
    except ImportError:
        raise IngestError("Reading scans needs the pytesseract package.") from None
    img = ImageOps.exif_transpose(img).convert("L")
    if max(img.size) < 1800:
        k = 1800 / max(img.size)
        img = img.resize((int(img.width * k), int(img.height * k)))
    try:
        # --psm 6 keeps label and value on one line, which is what forms need.
        return pytesseract.image_to_string(img, config="--psm 6 -c preserve_interword_spaces=1")
    except pytesseract.TesseractNotFoundError:
        raise IngestError("Reading scans needs the Tesseract program. Install it, or upload the original file.") from None


def _image(b: bytes, src) -> list[RawTable]:
    from PIL import Image, UnidentifiedImageError
    try:
        text = _ocr(Image.open(io.BytesIO(b)))
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise IngestError("The image could not be opened.") from None
    df = parse_text(text)
    return [RawTable(df, src, "scanned image (OCR): check the values")] if df is not None else _delimited(text, src)


def _pdf(b: bytes, src) -> list[RawTable]:
    import pdfplumber
    try:
        pdf = pdfplumber.open(io.BytesIO(b))
    except Exception as e:
        if "password" in repr(e).lower():
            raise IngestError("The PDF is password protected. Remove the password and upload it again.") from None
        raise IngestError("The PDF is damaged and could not be opened.") from None
    grids: list[pd.DataFrame] = []
    texts, scanned = [], False
    with pdf:
        for page in pdf.pages[:MAX_PDF_PAGES]:
            for t in page.extract_tables():
                g = pd.DataFrame([[" ".join(c.split()) if c else None for c in r] for r in t])
                if grids and g.shape[1] == grids[-1].shape[1] and _header_score(g.iloc[0].tolist()) < 2:
                    grids[-1] = pd.concat([grids[-1], g], ignore_index=True)  # table continues on the next page
                else:
                    grids.append(g)
            txt = page.extract_text(layout=False) or ""
            if len(txt.strip()) < 20:
                txt = _ocr(page.to_image(resolution=220).original)
                scanned = True
            texts.append(txt)
    out = [RawTable(d, f"{src} › table {i + 1}", "PDF table") for i, g in enumerate(grids) if (d := shape_grid(g)) is not None]
    if not out:
        df = parse_text("\n".join(texts))
        if df is not None:
            out = [RawTable(df, src, "scanned PDF (OCR): check the values" if scanned else "PDF form text")]
    return out


def _docx(b: bytes, src) -> list[RawTable]:
    import docx
    d = docx.Document(io.BytesIO(b))
    out = []
    for i, t in enumerate(d.tables):
        df = shape_grid(pd.DataFrame([[c.text.strip() or None for c in r.cells] for r in t.rows]))
        if df is not None:
            out.append(RawTable(df, f"{src} › table {i + 1}", "Word table"))
    if not out:
        df = parse_text("\n".join(p.text for p in d.paragraphs))
        out = [RawTable(df, src, "Word text")] if df is not None else []
    return out


def _excel(b: bytes, src, engine) -> list[RawTable]:
    out = []
    try:
        sheets = pd.read_excel(io.BytesIO(b), sheet_name=None, header=None, engine=engine)
    except Exception as e:
        raise IngestError(f"The workbook could not be opened ({type(e).__name__}). It may be password protected or damaged.") from None
    for name, g in sheets.items():
        df = shape_grid(g.astype(object).where(g.notna(), None))
        if df is not None and len(df):
            out.append(RawTable(df, f"{src} › {name}" if len(sheets) > 1 else src, "spreadsheet"))
    return out


def _sqlite(b: bytes, src) -> list[RawTable]:
    out = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "db.sqlite"
        p.write_bytes(b)
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            for (t,) in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'").fetchall():
                safe = t.replace('"', '""')
                df = pd.read_sql_query(f'select * from "{safe}" limit {MAX_ROWS}', con)
                if _header_score(list(df.columns)) >= 2:
                    out.append(RawTable(df, f"{src} › {t}", "database table"))
        except (sqlite3.DatabaseError, pd.errors.DatabaseError):
            raise IngestError("The database file is damaged.") from None
        finally:
            con.close()
    return out


def _bounded(stream, limit=MAX_UNPACKED) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise IngestError("The compressed file unpacks to more than 200 MB, so it was not opened.")
    return data


def _zip(b: bytes, src, depth) -> list[RawTable]:
    try:
        z = zipfile.ZipFile(io.BytesIO(b))
    except zipfile.BadZipFile:
        raise IngestError("The zip file is damaged.") from None
    names = z.namelist()
    if "[Content_Types].xml" in names:
        if any(n.startswith("xl/") for n in names):
            if "xl/workbook.bin" in names:
                raise IngestError("This is a binary .xlsb workbook. Save it as .xlsx and upload it again.")
            return _excel(b, src, "openpyxl")
        if any(n.startswith("word/") for n in names):
            return _docx(b, src)
        raise IngestError("PowerPoint and other Office files are not loan data. Upload Excel, Word or PDF.")
    if "mimetype" in names and b"spreadsheet" in z.read("mimetype"):
        return _excel(b, src, "odf")
    out, left, errs = [], MAX_UNPACKED, []
    members = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX")
               and not Path(i.filename).name.startswith(".")]
    if len(members) > MAX_MEMBERS:
        raise IngestError(f"The zip holds {len(members)} files; the limit is {MAX_MEMBERS}.")
    for info in members:
        if info.flag_bits & 1:
            raise IngestError("The zip is password protected.")
        with z.open(info) as fh:
            data = _bounded(fh, left)
        left -= len(data)
        try:
            out += read_raw(Path(info.filename).name, data, depth + 1)
        except IngestError as e:
            errs.append(f"{Path(info.filename).name}: {e}")
    if not out and errs:
        raise IngestError("; ".join(errs[:3]))
    return out


def _email(b: bytes, src, depth) -> list[RawTable]:
    msg = message_from_bytes(b, policy=email_policy.default)
    out = []
    for part in msg.iter_attachments():
        data = part.get_payload(decode=True)
        if data:
            try:
                out += read_raw(part.get_filename() or "attachment", data, depth + 1)
            except IngestError:
                continue
    body = msg.get_body(preferencelist=("plain", "html"))
    if body is not None:
        content = body.get_content()
        out += [RawTable(t.df, f"{src} › body", "email body") for t in _text(content, src)]
    return out


def read_raw(name: str, b: bytes, depth: int = 0) -> list[RawTable]:
    """Identify a file from its bytes and return every loan-like table inside it."""
    if depth > 3:
        raise IngestError("Archives are nested too deeply.")
    if not b:
        raise IngestError("The file is empty.")
    h = b[:16]
    if h[:4] == b"PK\x03\x04":
        return _zip(b, name, depth)
    if h[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        if name.lower().endswith((".doc", ".ppt", ".msg")):
            raise IngestError("Old binary Office files cannot be read. Save it as .docx, .xlsx or PDF.")
        return _excel(b, name, "xlrd")
    if b[:1024].lstrip()[:5] == b"%PDF-":
        return _pdf(b, name)
    for magic, opener in ((b"\x1f\x8b", lambda f: gzip.GzipFile(fileobj=f)), (b"BZh", bz2.BZ2File), (b"\xfd7zXZ", lzma.LZMAFile)):
        if h.startswith(magic):
            try:
                with opener(io.BytesIO(b)) as fh:
                    return read_raw(re.sub(r"\.(gz|bz2|xz)$", "", name), _bounded(fh), depth + 1)
            except (OSError, EOFError, lzma.LZMAError):
                raise IngestError("The compressed file is damaged.") from None
    if h[:4] == b"PAR1":
        return [RawTable(pd.read_parquet(io.BytesIO(b)), name, "Parquet")]
    if h[:6] == b"ARROW1":
        return [RawTable(pd.read_feather(io.BytesIO(b)), name, "Feather")]
    if h[:15] == b"SQLite format 3":
        return _sqlite(b, name)
    if h[:8] == b"\x89PNG\r\n\x1a\n" or h[:3] == b"\xff\xd8\xff" or h[:4] in (b"II*\x00", b"MM\x00*") or \
            h[:2] == b"BM" or (h[:4] == b"RIFF" and b[8:12] == b"WEBP") or h[:4] == b"GIF8":
        return _image(b, name)
    low = name.lower()
    if low.endswith(".dta"):
        return [RawTable(pd.read_stata(io.BytesIO(b)), name, "Stata")]
    if low.endswith((".pkl", ".pickle", ".joblib")) or h[:1] == b"\x80":
        raise IngestError("Pickle files can run code when opened, so FinSlash refuses them. Export to CSV or Parquet.")
    if low.endswith(".eml") or re.match(rb"(?i)(from|received|return-path|mime-version|delivered-to|subject|to|date):\s", b[:200]):
        return _email(b, name, depth)
    if b"\x00" in b[:4096] and h[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        raise IngestError("This binary format is not supported. Try CSV, Excel, JSON, PDF, Word or an image.")
    return _text(_decode(b), name)


# ------------------------------------------------------------- normalising
def propose_mapping(t: RawTable) -> dict[str, tuple[str | None, int]]:
    """Map each column to a canonical field; each field is claimed once, best match first."""
    hits = {c: S.match_header(c) for c in t.df.columns}
    order = sorted(hits, key=lambda c: -hits[c][1])
    used, out = set(), {}
    for c in order:
        key, conf = hits[c]
        if key and key not in used and t.df[c].notna().any():
            f = S.BY_KEY[key]
            if f.kind in ("money", "months", "years", "number", "percent", "rate", "score"):
                vals = t.df[c][~t.df[c].map(S.is_null)].head(200)
                if not len(vals) or vals.map(S.parse_number).notna().mean() < 0.5:
                    key, conf = None, 0  # header matched but the values do not fit
        elif key:
            key, conf = None, 0
        out[c] = (key, conf)
        if key:
            used.add(key)
    return {c: out[c] for c in t.df.columns}


def _money_column(s: pd.Series, header: str, key: str, notes: list[str], src: str) -> pd.Series:
    parsed = [S.parse_money(v) for v in s]
    x = pd.Series([p[0] for p in parsed], index=s.index, dtype=float)
    h = str(header).lower()
    m = re.search(r"\b(crores?|cr|lakhs?|lacs?|thousands?|k|millions?|mn)\b", re.sub(r"[^a-z]+", " ", h))
    if m and not s.map(lambda v: isinstance(v, str) and bool(re.search(r"\d\s*(l|lakhs?|lacs?|cr|crores?|k)\b", v, re.I))).any():
        unit = m.group(1).rstrip("s") if m.group(1) not in ("k", "mn", "cr") else m.group(1)
        x *= S._MULT[unit]
        notes.append(f"{src}: “{header}” is stated in {m.group(1)}, converted to full units.")
    if key in ("income", "co_income", "bank_credits"):
        head_annual = bool(S._ANNUAL.search(h.replace("_", " ")) or re.search(r"annual|yearly|ctc|lpa", h))
        annual = pd.Series([p[1] if p[1] is not None else head_annual for p in parsed], index=s.index).astype(bool)
        if annual.any():
            x = x.where(~annual, x / 12)
            notes.append(f"{src}: “{header}” holds yearly figures, divided by 12.")
    return x


def normalise(t: RawTable, mapping: dict[str, str | None], notes: list[str], issues: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(index=range(len(t.df)))
    for col, key in mapping.items():
        if not key:
            continue
        f, s, h = S.BY_KEY[key], t.df[col].reset_index(drop=True), str(col).lower()
        if f.kind == "money":
            out[key] = _money_column(s, col, key, notes, t.source)
        elif f.kind in ("months", "years"):
            d = [S.parse_duration(v) for v in s]
            x = pd.Series([a for a, _ in d], dtype=float)
            unit = pd.Series([u for _, u in d], dtype=object)
            says_y, says_m = bool(re.search(r"year|yrs?\b", h)), bool(re.search(r"month|mths?\b", h))
            default = "y" if says_y else "m" if says_m else ("y" if f.kind == "years" else None)
            if default is None:
                default = "y" if x.max() <= 40 and unit.isna().all() else "m"
                if default == "y":
                    notes.append(f"{t.source}: “{col}” has no unit and never exceeds 40, so it is read as years.")
            u = unit.where(unit.notna(), default)
            out[key] = x.where(u == "m", x * 12) if f.kind == "months" else x.where(u == "y", x / 12)
        elif f.kind == "number":
            out[key] = s.map(S.parse_number)
        elif f.kind in ("percent", "rate"):
            x = s.map(S.parse_number)
            out[key] = x * 100 if x.max() <= (1.5 if f.kind == "percent" else 1) and x.max() > 0 else x
        elif f.kind == "score":
            x = s.map(lambda v: 0.0 if S.squash(v) in ("nh", "ntc", "newtocredit", "nohistory") else S.parse_number(v))
            out[key] = x.where(x != -1, 0.0)
        elif f.kind == "flag":
            out[key] = s.map(S.parse_flag)
        elif f.kind == "history":
            out[key] = s.map(S.parse_history)
        elif f.kind == "date":
            out[key] = s.map(S.age_from_dob)
        elif f.kind == "choice":
            out[key] = s.map(lambda v, c=f.choices: S.parse_choice(v, c))
        else:
            out[key] = s.map(lambda v: None if S.is_null(v) else re.sub(r"\.0$", "", str(v)).strip())
        unread = out[key].isna() & ~s.map(S.is_null)
        for i in np.flatnonzero(unread.to_numpy())[:200]:
            issues.append({"row": int(i), "loan_id": out["loan_id"].iloc[i] if "loan_id" in out else None, "field": f.label, "problem": f"could not read “{str(s[i])[:40]}”"})
    return out


_RANGES = {"income": (0, 1e9), "co_income": (0, 1e9), "loan_amount": (1, 1e11), "term": (1, 480), "cibil": (300, 900),
           "age": (18, 100), "existing_emi": (0, 1e9), "property_value": (1, 1e12), "job_years": (0, 60), "bounces": (0, 100),
           "enquiries": (0, 100), "dpd": (0, 3000), "utilisation": (0, 200), "rate": (1, 60), "dependents": (0, 15),
           "rent": (0, 1e9), "expenses": (0, 1e9), "savings": (0, 1e12), "bank_credits": (0, 1e10), "itr_years": (0, 40)}
_NUMERIC = [f.key for f in S.FIELDS if f.kind not in ("text", "choice")]


def finalise(df: pd.DataFrame, notes: list[str], issues: list[dict], loan_unit: str = "auto") -> pd.DataFrame:
    df = df.copy()
    for k in S.KEYS:
        if k not in df:
            df[k] = np.nan if k in _NUMERIC else None
    for k in _NUMERIC:
        df[k] = pd.to_numeric(df[k], errors="coerce").astype(float)
    df["age"] = df["age"].fillna(df["dob"])
    df["self_employed"] = df["self_employed"].fillna(
        df["employment"].map({"Self-employed": 1.0, "Salaried": 0.0, "Government": 0.0, "Contract": 0.0, "Retired": 0.0}))
    df["employment"] = df["employment"].where(df["employment"].notna(),
                                              df["self_employed"].map({1.0: "Self-employed", 0.0: "Salaried"}))
    # IDs first, so every issue can name its application.
    ids = df["loan_id"].astype(object).where(df["loan_id"].notna(), None)
    ids = [v if v else f"APP-{i + 1:04d}" for i, v in enumerate(ids)]
    seen: dict[str, int] = {}
    fixed = []
    for i, v in enumerate(ids):
        seen[v] = seen.get(v, 0) + 1
        if seen[v] > 1:
            issues.append({"row": i, "field": "Application ID", "problem": f"“{v}” appears more than once"})
            v = f"{v} #{seen[v]}"
        fixed.append(v)
    df["loan_id"] = fixed

    inc = df["income"].fillna(0) + df["co_income"].fillna(0)
    if loan_unit == "auto":
        ratio = (df["loan_amount"] / inc.where(inc > 0)).median()
        if ratio < 0.2:
            loan_unit = "thousands"
            notes.append("Loan amounts were far too small next to monthly income, so they are read as thousands "
                         "(the convention in the original FinSlash dataset). Change this under “Units”.")
        else:
            loan_unit = "units"
    df["loan_amount"] *= {"units": 1, "thousands": 1e3, "lakhs": 1e5}[loan_unit]

    for k, (lo, hi) in _RANGES.items():
        bad = df[k].notna() & ~df[k].between(lo, hi)
        if k == "cibil":
            bad &= df[k] != 0  # 0 means "new to credit"
        for i in np.flatnonzero(bad.to_numpy()):
            issues.append({"row": int(i), "field": S.BY_KEY[k].label, "problem": f"{df[k].iloc[i]:g} is outside {lo:g} to {hi:g}, so it was set aside"})
        df.loc[bad, k] = np.nan
    for k in S.REQUIRED:
        for i in np.flatnonzero(df[k].isna().to_numpy()):
            if not (k == "income" and df["co_income"].iloc[i] > 0):
                issues.append({"row": int(i), "field": S.BY_KEY[k].label, "problem": "missing, and needed for a decision"})
    return df[S.KEYS]


def combine(frames: list[pd.DataFrame], notes: list[str]) -> pd.DataFrame:
    """Stack applicant tables, or join them when they describe the same applications."""
    base = frames[0]
    for f in frames[1:]:
        joined = False
        if "loan_id" in base and "loan_id" in f and f["loan_id"].notna().any():
            a, b = base["loan_id"].dropna(), f["loan_id"].dropna()
            if a.is_unique and b.is_unique and len(set(a) & set(b)) >= 0.5 * min(len(a), len(b)) and set(f) - set(base):
                x, y = base.set_index("loan_id"), f.set_index("loan_id")
                base = x.combine_first(y).reindex([*x.index, *[i for i in y.index if i not in x.index]]).reset_index()
                notes.append(f"Two tables share {len(set(a) & set(b))} application IDs, so they were joined.")
                joined = True
        if not joined:
            base = pd.concat([base, f], ignore_index=True)
    return base


def load(files: list[tuple[str, bytes]], overrides: dict[tuple[str, str], str | None] | None = None,
         loan_unit: str = "auto") -> tuple[Intake, list[str]]:
    """Read uploaded files into one applicant table. Returns the intake and per-file errors."""
    tables, errors = [], []
    for name, b in files:
        try:
            got = [t for t in read_raw(name, b) if t.df is not None and len(t.df)]
            if not got:
                errors.append(f"{name}: no applicant data found. FinSlash looks for columns or labels such as income, loan amount and term.")
            tables += got
        except IngestError as e:
            errors.append(f"{name}: {e}")
        except Exception as e:  # a malformed file must not take the app down
            errors.append(f"{name}: could not be read ({type(e).__name__}).")
    return assemble(tables, errors, overrides, loan_unit)


def assemble(tables, errors, overrides=None, loan_unit="auto"):
    overrides = overrides or {}
    notes, issues, frames, maps, read_as = [], [], [], [], []
    offset = 0
    for t in tables:
        t.df = t.df.head(MAX_ROWS)
        t.df.columns = _unique([str(c) for c in t.df.columns])
        prop = propose_mapping(t)
        chosen = {c: overrides.get((t.source, c), k) for c, (k, _) in prop.items()}
        for c, (_, conf) in prop.items():
            maps.append({"source": t.source, "column": c, "field": chosen[c],
                         "confidence": 100 if (t.source, c) in overrides else conf})
        if sum(k is not None for k in chosen.values()) < 2:
            continue
        local: list[dict] = []
        f = normalise(t, chosen, notes, local)
        issues += [{**i, "row": i["row"] + offset} for i in local]
        offset += len(f)
        frames.append(f)
        read_as.append(f"{t.source}: {t.how}, {len(f)} row{'s' if len(f) != 1 else ''}")
    mapping = pd.DataFrame(maps, columns=["source", "column", "field", "confidence"])
    if not frames:
        return Intake(pd.DataFrame(columns=S.KEYS), mapping, read_as=read_as), errors
    df = finalise(combine(frames, notes), notes, issues, loan_unit)
    ids = df["loan_id"].tolist()
    iss = pd.DataFrame([{"loan_id": i.get("loan_id") or (ids[i["row"]] if i["row"] < len(ids) else ""), "field": i["field"], "problem": i["problem"]} for i in issues],
                       columns=["loan_id", "field", "problem"]).drop_duplicates()
    return Intake(df, mapping, list(dict.fromkeys(notes)), iss, read_as), errors


def _unique(cols: list[str]) -> list[str]:
    seen, out = {}, []
    for c in cols:
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    return out
