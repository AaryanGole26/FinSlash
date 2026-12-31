"""Build the made-up demo applicants and one sample of every supported format.

    python scripts/make_samples.py
"""
import gzip
import io
import json
import sqlite3
import zipfile
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "samples"
FIRST = {"Male": "Arjun Rohan Vikram Kabir Nikhil Imran Joseph Harsh Farhan Tejas Omkar Sameer Dev Yash Aditya".split(),
         "Female": "Meera Ananya Priya Fatima Sneha Kavya Ritu Divya Zoya Isha Neha Pooja Tara Leela Nisha".split()}
LAST = "Deshmukh Iyer Khan Patil Nair Reddy Fernandes Gupta Shaikh Joshi Kulkarni Bose Menon Singh Thakur Pillai Rao Das".split()


def demo(n=80, seed=26) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = "Male" if r.random() < 0.58 else "Female"
        emp = r.choice(["Salaried", "Government", "Self-employed", "Contract"], p=[0.55, 0.12, 0.25, 0.08])
        age = int(r.integers(23, 57))
        inc = float(np.round(np.exp(r.normal(11.15, 0.45)) / 500) * 500)
        co = float(np.round(inc * r.uniform(0.3, 0.9) / 500) * 500) if r.random() < 0.42 else 0.0
        purpose = r.choice(["Home", "Personal", "Vehicle"], p=[0.72, 0.18, 0.10])
        if purpose == "Home":
            term = int(r.choice([15, 20, 25, 30], p=[0.2, 0.45, 0.2, 0.15]))
            loan = np.round((inc + co) * r.uniform(22, 62) / 50000) * 50000
            value = np.round(loan / r.uniform(0.55, 0.88) / 50000) * 50000
            rate = round(r.uniform(8.4, 9.8), 2)
        else:
            term = int(r.choice([3, 4, 5, 7]))
            loan = np.round((inc + co) * r.uniform(3, 14) / 5000) * 5000
            value, rate = np.nan, round(r.uniform(10.5, 15.5), 2)
        good = r.random() < 0.8
        score = int(np.clip(r.normal(768 if good else 668, 32), 480, 880))
        living = np.round((inc + co) * r.uniform(0.22, 0.42) / 500) * 500
        rows.append({
            "Application No": f"FS-{2601 + i}", "Applicant Name": f"{r.choice(FIRST[g])} {r.choice(LAST)}", "Gender": g, "Age": age,
            "Marital Status": "Married" if r.random() < min(0.15 + (age - 23) * 0.04, 0.85) else "Single", "Dependents": int(r.choice([0, 1, 2, 3], p=[0.4, 0.25, 0.25, 0.1])),
            "Education": "Graduate" if r.random() < 0.8 else "Not Graduate", "Employment Type": emp, "Years in Job": round(float(min(r.gamma(2.2, 2.6), age - 21)), 1),
            "Monthly Income (₹)": inc, "Co-applicant Income (₹)": co, "Loan Purpose": purpose, "Loan Amount": loan, "Tenure (Years)": term, "Interest Rate": rate,
            "Property Value": value, "Property Area": r.choice(["Urban", "Semiurban", "Rural"], p=[0.5, 0.32, 0.18]), "CIBIL Score": score,
            "Existing EMI": float(np.round(inc * r.uniform(0.04, 0.22) / 100) * 100) if r.random() < 0.5 else 0.0,
            "Credit Utilisation %": int(np.clip(r.normal(34 if good else 68, 18), 0, 99)), "EMI Bounces": int(r.poisson(0.08 if good else 0.9)),
            "Credit Enquiries": int(r.poisson(1.2 if good else 3.6)), "Max DPD": 0 if good or r.random() < 0.6 else int(r.choice([15, 35, 62, 95])),
            "Monthly Expenses": living, "Savings": np.round((inc + co) * r.uniform(0.8, 11) / 1000) * 1000,
            "Average Monthly Credits": np.round((inc + co) * r.uniform(0.9, 1.08) / 100) * 100, "Health Insurance": "Yes" if r.random() < 0.6 else "No",
            "KYC": "Complete" if r.random() < 0.95 else "Pending", "Title Clear": ("Yes" if r.random() < 0.95 else "Disputed") if purpose == "Home" else None,
            "ITR Years": int(r.integers(2, 8)) if emp == "Self-employed" else np.nan,
            "Mobile": f"90000{10000 + i * 137}", "PAN": f"ZZZPZ{1000 + i * 7}Q",
        })
    d = pd.DataFrame(rows).astype(object)

    def put(i, **kw):
        for k, v in kw.items():
            d.loc[i, k] = v
    # Hand-written cases that each show one thing.
    put(0, **{"Applicant Name": "Meera Kulkarni", "Gender": "Female", "Age": 34, "Employment Type": "Salaried", "Years in Job": 6.0, "Monthly Income (₹)": 82000, "Co-applicant Income (₹)": 0,
              "Dependents": 1, "Loan Purpose": "Home", "Loan Amount": 5000000, "Tenure (Years)": 15, "Interest Rate": 8.9, "Property Value": 6800000, "CIBIL Score": 781, "Existing EMI": 6500,
              "Credit Utilisation %": 22, "EMI Bounces": 0, "Credit Enquiries": 1, "Max DPD": 0, "Monthly Expenses": 24000, "Savings": 420000, "Average Monthly Credits": 81500, "KYC": "Complete",
              "Title Clear": "Yes", "ITR Years": np.nan, "Property Area": "Urban", "Health Insurance": "Yes"})
    ring = {"Mobile": "9000054321", "Loan Purpose": "Personal", "Property Value": np.nan, "Title Clear": None, "Employment Type": "Salaried", "Years in Job": 3.5, "Monthly Income (₹)": 64000,
            "Co-applicant Income (₹)": 0, "Dependents": 0, "Existing EMI": 4000, "CIBIL Score": 748, "Credit Utilisation %": 41, "EMI Bounces": 0, "Credit Enquiries": 4, "Max DPD": 0,
            "Monthly Expenses": 17000, "Average Monthly Credits": 63200, "Savings": 150000, "KYC": "Complete", "Age": 31, "ITR Years": np.nan, "Tenure (Years)": 5, "Interest Rate": 12.5, "Gender": "Male"}
    for i, nm, amt in ((11, "Rohan Thakur", 720000), (37, "Rohan Thakurr", 680000), (58, "R Thakur", 750000)):
        put(i, **{**ring, "Applicant Name": nm, "Loan Amount": amt})
    put(22, **{"Employment Type": "Salaried", "Years in Job": 4.0})
    put(22, **{"Monthly Income (₹)": 140000, "Co-applicant Income (₹)": 0, "Average Monthly Credits": 71000})
    return d


FORM = {"Application No": "FS-9001", "Applicant Name": "Tara Menon", "Age": "38", "Employment Type": "Salaried", "Years in Job": "7", "Monthly Income": "Rs 1,15,000",
        "Loan Purpose": "Home", "Loan Amount": "Rs 48,00,000", "Loan Tenure": "20 years", "Interest Rate": "8.9%", "Property Value": "Rs 65,00,000", "CIBIL Score": "772",
        "Existing EMI": "Rs 9,500", "Savings": "Rs 6,00,000", "KYC": "Complete"}


def write_all():
    OUT.mkdir(exist_ok=True)
    d = demo()
    d.to_csv(OUT / "demo_applicants.csv", index=False)
    s = d.head(12).copy()
    s.columns = [c.strip() for c in s.columns]
    s.to_csv(OUT / "semicolon.csv", index=False, sep=";")
    s.to_csv(OUT / "utf16_tabs.tsv", index=False, sep="\t", encoding="utf-16")
    s.to_json(OUT / "lines.jsonl", orient="records", lines=True)
    s.to_html(OUT / "table.html", index=False)
    s.astype({c: float for c in s.columns if pd.to_numeric(s[c], errors="coerce").notna().any() and s[c].map(lambda v: not isinstance(v, str)).all()}).astype(
        {c: "string" for c in s.columns if s[c].map(lambda v: isinstance(v, str)).any()}).to_parquet(OUT / "table.parquet")
    # A bank-style workbook: title rows above the header, amounts in lakh, yearly income.
    b = pd.DataFrame({"File No": s["Application No"], "Borrower": s["Applicant Name"], "Annual Income (₹ lakh)": s["Monthly Income (₹)"].astype(float) * 12 / 1e5,
                      "Loan Requested (₹ lakh)": s["Loan Amount"].astype(float) / 1e5, "Tenure (months)": s["Tenure (Years)"].astype(int) * 12, "Bureau Score": s["CIBIL Score"]})
    with pd.ExcelWriter(OUT / "bank_export_lakhs.xlsx", engine="openpyxl") as w:
        b.to_excel(w, index=False, startrow=4, sheet_name="Applications")
        w.sheets["Applications"]["A1"] = "Demo branch: retail loan applications (made-up data)"
        w.sheets["Applications"]["A2"] = "Amounts in ₹ lakh"
        pd.DataFrame(list(FORM.items())).to_excel(w, index=False, header=False, sheet_name="Single form")
    nested = {"batch": "demo", "applications": [{"applicationId": r["Application No"], "applicant": {"name": r["Applicant Name"], "age": r["Age"], "employment": {"type": r["Employment Type"], "monthlyIncome": r["Monthly Income (₹)"]}},
                                                 "loan": {"amount": r["Loan Amount"], "tenureYears": r["Tenure (Years)"], "purpose": r["Loan Purpose"]}, "bureau": {"creditScore": r["CIBIL Score"]}} for r in s.to_dict("records")]}
    (OUT / "nested.json").write_text(json.dumps(nested, indent=1, default=float), encoding="utf-8")
    xml = "".join(f"<application id='{r['Application No']}'><applicant><name>{r['Applicant Name']}</name><age>{r['Age']}</age></applicant><monthly_income>{r['Monthly Income (₹)']}</monthly_income>"
                  f"<loan><loan_amount>{r['Loan Amount']}</loan_amount><tenure>{r['Tenure (Years)']} years</tenure></loan><cibil>{r['CIBIL Score']}</cibil></application>" for r in s.to_dict("records"))
    (OUT / "applications.xml").write_text(f"<?xml version='1.0' encoding='UTF-8'?><batch>{xml}</batch>", encoding="utf-8")
    db = OUT / "loans.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    b.to_sql("applications", con, index=False)
    con.close()
    (OUT / "letter.txt").write_text(
        "To the branch manager,\n\nMy name is Kabir Joshi. I am applying for a home loan.\nMy monthly income is Rs 95,000 and my existing EMI is Rs 12,000.\n"
        "The loan amount is 42 lakh and the tenure is 20 years.\nMy CIBIL score is 758. The property value is Rs 58 lakh.\nAge: 35\nEmployment type: Salaried\n", encoding="utf-8")
    import docx
    doc = docx.Document()
    doc.add_heading("Loan application form (made-up data)", 1)
    t = doc.add_table(rows=0, cols=2)
    for k, v in FORM.items():
        c = t.add_row().cells
        c[0].text, c[1].text = k, v
    doc.save(OUT / "form.docx")
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(OUT / "form.pdf"), pagesize=A4)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(60, 780, "Loan application form (made-up data)")
    c.setFont("Helvetica", 11)
    for i, (k, v) in enumerate(FORM.items()):
        c.drawString(60, 745 - 24 * i, f"{k}:")
        c.drawString(230, 745 - 24 * i, v)
    c.save()
    import pdfplumber
    with pdfplumber.open(OUT / "form.pdf") as pdf:
        pdf.pages[0].to_image(resolution=130).original.convert("L").rotate(0.4, fillcolor=255).save(OUT / "scanned_form.png")
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = "branch@example.com", "credit@example.com", "Applications for review"
    m.set_content("Two files attached for review.\n")
    m.add_attachment((OUT / "semicolon.csv").read_bytes(), maintype="text", subtype="csv", filename="applications.csv")
    (OUT / "email.eml").write_bytes(bytes(m))
    (OUT / "table.csv.gz").write_bytes(gzip.compress((OUT / "semicolon.csv").read_bytes(), mtime=0))
    # Applications in one file, bureau scores in another: FinSlash joins them on the ID.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("applications.csv", s[["Application No", "Applicant Name", "Monthly Income (₹)", "Loan Amount", "Tenure (Years)"]].to_csv(index=False))
        z.writestr("bureau.json", s[["Application No", "CIBIL Score", "Credit Enquiries", "Max DPD"]].to_json(orient="records"))
    (OUT / "two_files.zip").write_bytes(buf.getvalue())


if __name__ == "__main__":
    write_all()
    print("\n".join(f"{p.name}  {p.stat().st_size:,} bytes" for p in sorted(OUT.iterdir())))
