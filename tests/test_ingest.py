import io
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finslash import ingest, schema

S = Path(__file__).resolve().parent.parent / "samples"
FORM = {"loan_id": "FS-9001", "income": 115000, "loan_amount": 4800000, "term": 240, "cibil": 772, "age": 38, "existing_emi": 9500, "property_value": 6500000, "savings": 600000, "rate": 8.9}


def one(name, data):
    r, e = ingest.load([(name, data if isinstance(data, bytes) else data.encode())])
    assert not e, e
    return r


@pytest.mark.parametrize("f", ["semicolon.csv", "utf16_tabs.tsv", "lines.jsonl", "table.html", "table.parquet", "nested.json", "applications.xml", "loans.sqlite",
                               "email.eml", "table.csv.gz", "two_files.zip", "bank_export_lakhs.xlsx"])
def test_every_table_format_gives_the_same_numbers(f, demo):
    got = one(f, (S / f).read_bytes()).applicants.head(12)
    want = demo.head(12)
    for k in ("income", "loan_amount", "term", "cibil"):
        np.testing.assert_allclose(got[k].to_numpy(float), want[k].to_numpy(float), rtol=1e-9, err_msg=k)
    assert got["loan_id"].tolist() == want["loan_id"].tolist()


@pytest.mark.parametrize("f", ["form.pdf", "form.docx", "scanned_form.png"])
def test_forms_and_scans(f):
    if f.endswith("png") and not shutil.which("tesseract"):
        pytest.skip("Tesseract is not installed")
    a = one(f, (S / f).read_bytes()).applicants
    assert len(a) == 1
    for k, v in FORM.items():
        assert a[k].iloc[0] == v, k


def test_letter_in_sentences():
    a = one("letter.txt", (S / "letter.txt").read_bytes()).applicants.iloc[0]
    assert (a["name"], a["income"], a["loan_amount"], a["term"], a["cibil"], a["existing_emi"], a["property_value"]) == ("Kabir Joshi", 95000, 4200000, 240, 758, 12000, 5800000)


def test_old_excel_and_opendocument():
    df = pd.DataFrame({"Loan ID": ["A1", "A2"], "Income": [50000, 60000], "Loan Amount": [900000, 1200000], "Term": [120, 240]})
    import xlwt
    wb = xlwt.Workbook()
    ws = wb.add_sheet("x")
    for j, c in enumerate(df.columns):
        ws.write(0, j, c)
        for i, v in enumerate(df[c]):
            ws.write(i + 1, j, v if isinstance(v, str) else float(v))
    b = io.BytesIO()
    wb.save(b)
    o = io.BytesIO()
    df.to_excel(o, index=False, engine="odf")
    for name, buf in (("a.xls", b), ("a.ods", o)):
        assert one(name, buf.getvalue()).applicants["loan_amount"].tolist() == [900000, 1200000]


def test_wrong_extension_does_not_matter():
    assert len(one("mystery.dat", (S / "bank_export_lakhs.xlsx").read_bytes()).applicants) == 13


def test_markdown_yaml_rtf():
    assert one("t.md", "| ID | Income | Loan Amount | Term |\n|---|---|---|---|\n| X1 | 50,000 | 9 lakh | 10 years |").applicants["term"].iloc[0] == 120
    y = "applications:\n  - loan_id: Y1\n    monthly_income: 70000\n    loan_amount: 2000000\n    tenure: 15 years\n"
    assert one("t.yaml", y).applicants["loan_amount"].iloc[0] == 2000000
    r = r"{\rtf1\ansi Applicant Name: Isha Das\par Monthly Income: Rs 64,000\par Loan Amount: 12 lakh\par Tenure: 10 years\par}"
    assert one("t.rtf", r).applicants["income"].iloc[0] == 64000


def test_original_dataset_is_read_in_thousands(original):
    assert original["loan_amount"].iloc[0] == 110000 and original["term"].iloc[0] == 360 and len(original) == 367


def test_transposed_sheet():
    a = one("t.csv", "Field,App one,App two\nLoan ID,T1,T2\nMonthly Income,50000,80000\nLoan Amount,1000000,2500000\nTenure (years),10,20\n").applicants
    assert a["loan_id"].tolist() == ["T1", "T2"] and a["term"].tolist() == [120, 240]


@pytest.mark.parametrize("text,want", [("₹12,50,000", 1250000), ("1.2 lakh", 120000), ("Rs. 85,000/-", 85000), ("2 cr", 2e7), ("85k", 85000), ("$1,234.56", 1234.56),
                                       ("1.234.567,89", 1234567.89), ("(500)", -500), ("Nil", 0), ("3+", 3)])
def test_money(text, want):
    assert schema.parse_money(text)[0] == pytest.approx(want)


def test_yearly_income_and_units():
    a = one("a.csv", "ID,CTC,Loan Amount,Tenure\nA,12 LPA,30 lakh,20\nB,\"9,60,000\",25 lakh,15\n").applicants
    assert a["income"].tolist() == [100000, 80000] and a["term"].tolist() == [240, 180]


@pytest.mark.parametrize("v,want", [("20 years", (20, "y")), ("2 yrs 6 months", (30, "m")), ("360", (360, None)), ("< 1 year", (1, "y"))])
def test_duration(v, want):
    assert schema.parse_duration(v) == want


def test_impossible_values_are_set_aside_and_reported():
    r = one("a.csv", "ID,Income,Loan Amount,Term,CIBIL,Age\nA,50000,1000000,120,1200,34\nB,-5,1000000,120,700,430\n")
    assert np.isnan(r.applicants["cibil"].iloc[0]) and np.isnan(r.applicants["income"].iloc[1]) and np.isnan(r.applicants["age"].iloc[1])
    assert {"Credit score", "Monthly income", "Age"} <= set(r.issues["field"])


def test_duplicate_ids_stay_separate():
    r = one("a.csv", "ID,Income,Loan Amount,Term\nA,50000,1000000,120\nA,60000,1000000,120\n")
    assert r.applicants["loan_id"].is_unique and "appears more than once" in r.issues["problem"].iloc[0]


def test_pickles_are_refused():
    r, e = ingest.load([("x.pkl", pickle.dumps({"a": 1}))])
    assert "refuses" in e[0] and not len(r.applicants)


def test_xml_entities_are_not_expanded():
    evil = "<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///etc/passwd'>]><b><a id='1'><income>50000</income><loan_amount>&e;</loan_amount></a><a id='2'><income>1</income><loan_amount>5</loan_amount></a></b>"
    r, _ = ingest.load([("x.xml", evil.encode())])
    assert "root:" not in r.applicants.to_csv()


def test_zip_bomb_is_stopped(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_UNPACKED", 10_000)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.csv", "0" * 1_000_000)
    monkeypatch.setattr(ingest._bounded, "__defaults__", (10_000,))
    assert "not opened" in ingest.load([("a.zip", b.getvalue())])[1][0]


@pytest.mark.parametrize("name,data", [("e.csv", b""), ("j.json", b"{broken"), ("p.pdf", b"%PDF-1.4 nope"), ("z.zip", b"PK\x03\x04junk"), ("r.bin", bytes(range(256)) * 20), ("n.txt", b"hello there"),
                                       ("x.xml", b"<a><b></a>"), ("d.sqlite", b"SQLite format 3\x00" + b"x" * 200), ("i.png", b"\x89PNG\r\n\x1a\n" + b"x" * 50), ("g.gz", b"\x1f\x8bxx")])
def test_bad_files_give_a_message_not_a_crash(name, data):
    r, e = ingest.load([(name, data)])
    assert len(e) == 1 and e[0].startswith(name) and not len(r.applicants)


def test_pdf_table_that_runs_over_several_pages():
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
    rows = [["Loan ID", "Monthly Income", "Loan Amount", "Tenure (months)", "CIBIL"]] + [[f"P{i}", f"{40000 + i * 500:,}", f"{900000 + i * 1000:,}", "120", str(700 + i % 90)] for i in range(90)]
    b = io.BytesIO()
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    SimpleDocTemplate(b).build([t])
    a = one("t.pdf", b.getvalue()).applicants
    assert len(a) == 90 and a["loan_id"].is_unique and a["income"].iloc[-1] == 40000 + 89 * 500
