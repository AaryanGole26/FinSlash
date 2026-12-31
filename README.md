# FinSlash

**Drop in any file. Get loan decisions with the reasons attached.**

[Live app](https://finslash-3jt.streamlit.app/) · [Portfolio](https://aaryan-gole.netlify.app/#project-3) · [Demo video](https://aaryan-gole.netlify.app/assets/videos/finslash-demo.mp4)

FinSlash reads loan applications from almost any format, checks them against real lending rules, and says approve, decline or send to a person. When the answer is no, it works out the smallest change that would make it a yes. Built by the 3JT Team.

## What it does

| Feature | What you get |
|---|---|
| **Any-format intake** | CSV, TSV, Excel (.xlsx, .xls), OpenDocument, JSON, JSON Lines, XML, HTML, YAML, Parquet, Feather, Stata, SQLite, PDF, Word, RTF, email, plain letters, photos and scans, and zips of these. Files are recognised by content, not extension. |
| **Unit sense** | Reads `₹12,50,000`, `1.2 lakh`, `12 LPA`, `20 yrs` and `1.234,56`. Turns yearly income into monthly. Every conversion is listed, and you can correct any column. |
| **Real-life rules** | 20+ checks: credit score, EMI load, rate-rise test, RBI loan-to-value caps, age at loan end, job tenure, bounced EMIs, days past due, enquiries, card use, savings, tax returns, property papers, KYC, and declared income against the bank statement. |
| **Path to Yes** | The smallest change that gets approved: a smaller loan, a different term, a co-applicant or closing a loan. Each suggestion is re-run through the whole engine before it is shown. |
| **Shock Lab** | Plays the household's next five years 2,000 times with job loss, hospital bills and rate moves, and shows how far income can fall before it breaks. |
| **Stack Radar** | Links applications that share a phone, PAN, email, address, property or finances. In the demo, three loans that each look safe at 33% of income come to 82% together. |
| **Bias Mirror** | Re-runs every applicant with gender, marital status, education and area swapped, then checks approval rates and stand-in variables. |
| **Portfolio** | Picks the best set of loans for a budget with integer programming, and simulates a 1-in-100 bad outcome. |
| **Decision ledger** | Final decisions and overrides in a hash chain. Editing, removing or reordering an entry breaks it. |
| **Memo and letter** | A printable decision memo, and a plain letter to the applicant with the real reasons. |

![One applicant](ss/Applicant.png)

## Run it

```bash
git clone https://github.com/AaryanGole26/FinSlash.git
cd FinSlash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 or newer. Reading photos and scans also needs [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html). On Streamlit Community Cloud, `packages.txt` installs it.

The app opens with 80 made-up applicants. `samples/` has one file per format to try.

## What it needs

Income, loan amount and term are enough to start. Everything else sharpens the answer. A missing fact is listed as something to verify and is never assumed to be fine.

## How the decision is made

1. **Rules first.** Any failed hard rule means decline. Any doubt means a person looks at it.
2. **Model second.** A gradient-boosted model, trained on 614 past decisions, scores how closely a file matches past approvals. It can ask for a human look. It cannot decline anyone, and it stays silent on loans unlike its training data.
3. **Two guarantees in the model.** A clean credit history never lowers the score, and neither does asking for less.
4. **Reasons always.** Model scores are explained with exact Shapley values, computed over every combination of inputs.

## Tested, with the numbers

Version 1 turned out to be copying one column. On all 367 candidates its answer matched `Credit_History`, and setting every income to zero changed nothing.

| On the same held-out folds | Version 1 | Version 2 |
|---|---|---|
| Ranking quality (AUC) | 0.730 | 0.781 |
| Accuracy | 80.9% | 81.9% |
| Score error (Brier, lower is better) | 0.155 | 0.144 |

The AUC gain is +0.051, with a 95% range of -0.0004 to +0.103 (p = 0.052): likely real, on a dataset too small to be certain. Rebuild these with `python scripts/evaluate.py`.

```bash
pip install -r requirements-dev.txt
pytest
```

## Limits

- The training data records who was approved, not who repaid. No score here is a chance of repayment.
- Default risk comes from a simulation with stated assumptions. It ranks households by fragility and is not fitted to real defaults.
- Loan-to-value caps, the 90-day default rule and KYC follow RBI rules. Other limits are common lender practice or FinSlash settings. Each check says which, and the main ones can be changed in the sidebar.
- It supports a lending decision. It does not replace a credit officer or a bureau report.

## Layout

```
app.py                 the interface
finslash/ingest.py     any file to one table
finslash/schema.py     field names, header matching, units
finslash/policy.py     rules and the decision
finslash/model.py      model, exact Shapley values, conformal sets
finslash/paths.py      Path to Yes
finslash/stress.py     Shock Lab
finslash/links.py      Stack Radar
finslash/fairness.py   Bias Mirror
finslash/portfolio.py  budget allocation and loss simulation
finslash/ledger.py     hash-chained decisions
tests/                 the test suite
```

## Built with

Python, Streamlit, scikit-learn, pandas, NumPy, SciPy, Altair, pdfplumber and Tesseract.

## Licence

MIT. See [LICENSE](LICENSE).
