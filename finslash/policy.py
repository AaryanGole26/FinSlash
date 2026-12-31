"""The decision engine: real lending rules first, model second, reasons always.

Three outcomes. DECLINE needs a hard rule to fail. REFER sends the file to a person.
APPROVE means every rule that could be checked passed; anything not supplied becomes
a condition to verify, and is never assumed to be fine.

The model cannot decline anyone. The most it can do is ask for a human look, and it
stays silent on applications unlike the ones it was trained on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .finance import emi
from .model import ApprovalModel, features

APPROVE, REFER, DECLINE = "APPROVE", "REFER", "DECLINE"
RBI, PRACTICE, HOUSE = "RBI rule", "Common lender practice", "FinSlash setting"


@dataclass(frozen=True)
class Policy:
    default_rate: float = 9.0  # used when the file gives no rate
    stress_add: float = 2.0  # percentage points added in the stressed EMI test
    foir_refer: float = 50.0
    foir_max: float = 60.0
    foir_stress: float = 60.0
    cibil_min: int = 650
    cibil_good: int = 725
    min_age: int = 21
    max_age_maturity: int = 70
    retirement_age: int = 60
    min_job_years: float = 1.0
    min_business_years: float = 3.0
    max_bounces: int = 3
    max_enquiries: int = 4
    max_utilisation: float = 80.0
    buffer_months: float = 3.0
    living_share: float = 0.30  # living costs as a share of income when not supplied
    living_per_dependent: float = 0.05
    income_match: float = 0.80  # bank credits must reach this share of declared income
    score_refer: float = 0.50
    currency: str = "₹"
    flat_ltv: float = 80.0  # used outside India

    def ltv_cap(self, loan: float) -> float:
        if self.currency != "₹":
            return self.flat_ltv
        return 90.0 if loan <= 30e5 else 80.0 if loan <= 75e5 else 75.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Check:
    id: str
    name: str
    status: str  # pass | refer | fail | unknown
    detail: str
    source: str
    fix: str = ""


@dataclass
class Decision:
    loan_id: str
    outcome: str
    checks: list[Check]
    score: float
    score_low: float
    score_high: float
    model_view: str  # approve | reject | either | unusual | outside
    numbers: dict = field(default_factory=dict)

    @property
    def reasons(self) -> list[Check]:
        rank = {"fail": 0, "refer": 1}
        return sorted((c for c in self.checks if c.status in rank), key=lambda c: rank[c.status])

    @property
    def conditions(self) -> list[Check]:
        return [c for c in self.checks if c.status == "unknown"]


def money(x: float, cur: str = "₹") -> str:
    """₹12.5 lakh style for rupees, thousands separators elsewhere."""
    if x is None or not np.isfinite(x):
        return "not given"
    if cur == "₹":
        a = abs(x)
        if a >= 1e7:
            return f"₹{x / 1e7:,.2f} crore"
        if a >= 1e5:
            return f"₹{x / 1e5:,.2f} lakh"
    return f"{'-' if x < 0 else ''}{cur}{abs(x):,.0f}"


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def core_numbers(a: dict, pol: Policy) -> dict:
    """Affordability figures. Gender, marital status and education are never read here."""
    inc = (a["income"] if _ok(a["income"]) else 0) + (a["co_income"] if _ok(a["co_income"]) else 0)
    rate = a["rate"] if _ok(a["rate"]) else pol.default_rate
    term = a["term"]
    loan = a["loan_amount"]
    pay = emi(loan, rate, term) if _ok(loan) and _ok(term) else np.nan
    stress = emi(loan, rate + pol.stress_add, term) if np.isfinite(pay) else np.nan
    old = a["existing_emi"] if _ok(a["existing_emi"]) else 0.0
    deps = a["dependents"] if _ok(a["dependents"]) else 0.0
    share = min(pol.living_share + pol.living_per_dependent * deps, 0.55)
    living = a["expenses"] if _ok(a["expenses"]) else share * inc
    rent = a["rent"] if _ok(a["rent"]) else 0.0
    foir = 100 * (old + pay) / inc if inc > 0 else np.nan
    left = inc - old - pay - living - rent
    burn = living + rent + old + pay
    return {"income": inc, "rate": rate, "emi": pay, "stress_emi": stress, "existing_emi": old, "living": living,
            "living_assumed": not _ok(a["expenses"]), "rate_assumed": not _ok(a["rate"]), "rent": rent, "foir": foir,
            "foir_stress": 100 * (old + stress) / inc if inc > 0 else np.nan, "left_over": left,
            "buffer_months": a["savings"] / burn if _ok(a["savings"]) and burn > 0 else np.nan,
            "ltv": 100 * loan / a["property_value"] if _ok(a["property_value"]) and _ok(loan) else np.nan,
            "total_interest": pay * term - loan if np.isfinite(pay) else np.nan}


def run_checks(a: dict, n: dict, pol: Policy) -> list[Check]:
    c: list[Check] = []
    m = lambda v: money(v, pol.currency)  # noqa: E731

    def add(id, name, status, detail, source, fix=""):
        c.append(Check(id, name, status, detail, source, fix))

    def tier(v, warn, fail, high_is_bad=True):
        if high_is_bad:
            return "fail" if v > fail else "refer" if v > warn else "pass"
        return "fail" if v < fail else "refer" if v < warn else "pass"

    secured = _ok(a["property_value"]) and a["purpose"] not in ("Personal", "Vehicle", "Education")
    selfemp = a["employment"] == "Self-employed" or a["self_employed"] == 1

    # --- the file itself
    if not n["income"] > 0:
        add("income", "Income", "fail", "No income is stated, so nothing can repay the loan.", HOUSE, "Supply proof of income.")
    if not _ok(a["loan_amount"]) or not _ok(a["term"]):
        missing = " and ".join(w for w, k in (("loan amount", "loan_amount"), ("loan term", "term")) if not _ok(a[k]))
        add("request", "Loan request", "refer", f"The {missing} is missing, so the EMI cannot be worked out.", HOUSE, f"Supply the {missing}.")

    # --- credit behaviour
    s, h = a["cibil"], a["credit_history"]
    if _ok(s) and s == 0:
        add("credit", "Credit score", "refer", "New to credit: there is no score to judge.", PRACTICE,
            "Add a co-applicant with a credit record, or show 12 months of rent and utility payments.")
    elif _ok(s):
        st = tier(s, pol.cibil_good, pol.cibil_min, high_is_bad=False)
        if h == 0 and st == "pass":
            add("credit", "Credit score", "refer", f"The score is {s:.0f} but the history is marked bad. The two disagree.", HOUSE, "Pull a fresh bureau report.")
        else:
            add("credit", "Credit score", st, f"{s:.0f}. {pol.cibil_good} or more passes, below {pol.cibil_min} fails.", PRACTICE,
                "" if st == "pass" else f"Clear overdue amounts and bring card use down until the score reaches {pol.cibil_good}.")
    elif h == 0:
        add("credit", "Credit history", "fail", "The credit history is marked bad.", PRACTICE, "Clear past defaults and get a fresh bureau report.")
    elif h == 1:
        add("credit", "Credit history", "pass", "The credit history is clean. No score was supplied.", PRACTICE)
    else:
        add("credit", "Credit history", "refer", "Neither a score nor a history was supplied. This is not assumed to be good.", HOUSE, "Pull a bureau report.")
    if _ok(a["dpd"]):
        d = a["dpd"]
        add("dpd", "Late payments", "fail" if d >= 90 else "refer" if d >= 30 else "pass",
            f"Worst delay in 24 months was {d:.0f} days. At 90 days a loan becomes a non-performing asset.", RBI if d >= 90 else PRACTICE,
            "" if d < 30 else "Keep every EMI on time and reapply once the delay is outside the 24-month window.")
    if a["settled"] == 1:
        add("settled", "Settled or written-off loan", "refer", "A past loan was settled for less than owed or written off.", PRACTICE,
            "Pay the balance and obtain a no-dues certificate.")
    if _ok(a["bounces"]):
        b = a["bounces"]
        add("bounces", "Bounced payments", "fail" if b >= pol.max_bounces else "refer" if b >= 1 else "pass",
            f"{b:.0f} in the last 12 months. {pol.max_bounces} or more fails.", HOUSE, "" if b < 1 else "Keep 6 to 12 months of statements with no bounce.")
    if _ok(a["enquiries"]):
        e = a["enquiries"]
        add("enquiries", "Credit enquiries", "refer" if e > pol.max_enquiries else "pass",
            f"{e:.0f} in 6 months. More than {pol.max_enquiries} suggests borrowing from many places at once.", HOUSE,
            "" if e <= pol.max_enquiries else "Stop new applications for 6 months.")
    if _ok(a["utilisation"]):
        u = a["utilisation"]
        add("utilisation", "Credit card use", "refer" if u > pol.max_utilisation else "pass", f"{u:.0f}% of the limit is in use.", HOUSE,
            "" if u <= pol.max_utilisation else "Pay cards down below 30% of the limit.")

    # --- affordability
    if np.isfinite(n["foir"]):
        st = tier(n["foir"], pol.foir_refer, pol.foir_max)
        add("foir", "EMIs against income", st, f"All EMIs take {n['foir']:.0f}% of income. Above {pol.foir_refer:.0f}% needs review, above {pol.foir_max:.0f}% fails.",
            PRACTICE, "" if st == "pass" else "Borrow less, take a longer term, close an existing loan or add a co-applicant.")
        st = "refer" if n["foir_stress"] > pol.foir_stress else "pass"
        add("stress", "EMI if rates rise", st, f"At {pol.stress_add:g} points higher, EMIs would take {n['foir_stress']:.0f}% of income. The limit is {pol.foir_stress:.0f}%.",
            HOUSE, "" if st == "pass" else "Borrow less or fix the rate.")
        st = "fail" if n["left_over"] < 0 else "pass"
        note = " Living costs are estimated from income and dependents." if n["living_assumed"] else ""
        add("left_over", "Money left each month", st, f"{m(n['left_over'])} after EMIs, rent and living costs.{note}", HOUSE,
            "" if st == "pass" else "The household would run short every month. Borrow less or cut fixed costs.")
    if np.isfinite(n["buffer_months"]):
        st = "refer" if n["buffer_months"] < 1 else "pass"
        add("buffer", "Emergency fund", st, f"Savings cover {n['buffer_months']:.1f} months of outgoings. {pol.buffer_months:g} or more is comfortable.", HOUSE,
            "" if st == "pass" else f"Build savings to {pol.buffer_months:g} months of outgoings.")

    # --- security
    if secured and np.isfinite(n["ltv"]):
        cap = pol.ltv_cap(a["loan_amount"])
        st = "fail" if n["ltv"] > cap + 1e-9 else "pass"
        add("ltv", "Loan against property value", st, f"{n['ltv']:.0f}% of the value. The cap for this loan size is {cap:.0f}%.",
            RBI if pol.currency == "₹" and a["purpose"] in ("Home", None) else HOUSE, "" if st == "pass" else "Raise the down payment.")
    if a["title_clear"] == 0:
        add("title", "Property papers", "refer", "The title is not clear. No lender pays out until it is.", PRACTICE, "Get a legal search report and an encumbrance certificate.")

    # --- working life
    if _ok(a["age"]):
        if a["age"] < 18:
            add("age", "Age", "fail", "The applicant is a minor.", PRACTICE)
        else:
            end = a["age"] + (a["term"] if _ok(a["term"]) else 0) / 12
            limit = pol.max_age_maturity
            past_work = end > pol.retirement_age and a["employment"] in ("Salaried", "Government", "Contract")
            st = "fail" if end > limit else "refer" if past_work or a["age"] < pol.min_age else "pass"
            add("age", "Age when the loan ends", st, f"{end:.0f}. The limit is {limit}" + (f", and salaried income is expected to stop near {pol.retirement_age}." if past_work else "."),
                PRACTICE, "" if st == "pass" else "Shorten the term, or add a younger co-applicant.")
    if a["employment"] == "Unemployed":
        add("job", "Employment", "refer", "The applicant is not working.", PRACTICE, "Add an earning co-applicant.")
    elif _ok(a["job_years"]):
        need = pol.min_business_years if selfemp else pol.min_job_years
        st = "refer" if a["job_years"] < need else "pass"
        add("job", "Time in business" if selfemp else "Time in job", st, f"{a['job_years']:.1f} years. {need:g} or more is expected.", PRACTICE,
            "" if st == "pass" else "Show earlier experience, or reapply after reaching it.")
    if selfemp and _ok(a["itr_years"]):
        st = "refer" if a["itr_years"] < 2 else "pass"
        add("itr", "Tax returns", st, f"{a['itr_years']:.0f} years filed. Self-employed applicants need at least 2.", PRACTICE, "" if st == "pass" else "File the missing returns.")
    if _ok(a["bank_credits"]) and n["income"] > 0:
        r = a["bank_credits"] / n["income"]
        st = "refer" if r < pol.income_match else "pass"
        add("income_match", "Income matches bank statement", st, f"Bank credits are {100 * r:.0f}% of declared income. {100 * pol.income_match:.0f}% or more is expected.",
            HOUSE, "" if st == "pass" else "Explain the gap with payslips or tax returns.")
    if a["kyc"] == 0:
        add("kyc", "Identity checks", "refer", "KYC is not complete. The loan cannot be paid out without it.", RBI, "Complete KYC.")

    # --- what nobody told us
    want = [("cibil", "Credit score"), ("existing_emi", "Existing EMIs"), ("age", "Age"), ("bank_credits", "Income proof from bank statement"), ("kyc", "KYC")]
    want += [("itr_years", "Tax returns")] if selfemp else [("job_years", "Time in job")]
    want += [("property_value", "Property value")] if a["purpose"] in (None, "Home", "Against property") else []
    want += [("title_clear", "Property papers")] if secured or a["purpose"] == "Home" else []
    for k, name in want:
        if not _ok(a[k]):
            add(f"need_{k}", name, "unknown", "Not in the file. Verify before paying out.", HOUSE)
    return c


def decide_many(df: pd.DataFrame, model: ApprovalModel, pol: Policy, with_range: bool = True) -> list[Decision]:
    if df.empty:
        return []
    X = features(df)
    p = model.score(X)
    lo, hi = model.score_range(X) if with_range else (p, p)
    seen = model.in_range(X)
    views = [v if ok else "outside" for v, ok in zip(model.verdict_sets(p), seen)] if with_range else [""] * len(p)
    out = []
    for i, a in enumerate(df.astype(object).where(df.notna(), None).to_dict("records")):
        n = core_numbers(a, pol)
        checks = run_checks(a, n, pol)
        known = np.isfinite(X["loan_to_income"].iloc[i])
        if known and seen[i] and p[i] < pol.score_refer:
            checks.append(Check("model", "Match with past approvals", "refer",
                                f"{100 * p[i]:.0f} out of 100. Past reviewers turned down most files like this one.", HOUSE,
                                "A person should look at this file."))
        st = {c.status for c in checks}
        outcome = DECLINE if "fail" in st else REFER if "refer" in st else APPROVE
        out.append(Decision(a["loan_id"], outcome, checks, float(p[i]), float(lo[i]), float(hi[i]), views[i], n))
    return out


def summary_table(df: pd.DataFrame, decisions: list[Decision]) -> pd.DataFrame:
    return pd.DataFrame([{
        "loan_id": d.loan_id, "name": r["name"], "decision": d.outcome,
        "main_reason": d.reasons[0].name if d.reasons else f"Passed, {len(d.conditions)} to verify" if d.conditions else "All checks passed",
        "score": round(100 * d.score), "income": d.numbers["income"], "loan_amount": r["loan_amount"], "term": r["term"],
        "emi": d.numbers["emi"], "foir": d.numbers["foir"], "ltv": d.numbers["ltv"], "to_verify": len(d.conditions),
    } for d, r in zip(decisions, df.to_dict("records"))])
