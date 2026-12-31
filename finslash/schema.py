"""Canonical applicant schema: field names, header matching and value parsing.

Every file, whatever its format, ends up as a table with these columns.
Money is in plain currency units, income is monthly, terms are in months.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    kind: str  # money | months | years | number | percent | rate | flag | history | score | date | choice | text
    aliases: tuple[str, ...]
    group: str = "core"
    choices: dict = field(default_factory=dict)


_AREA = {"urban": "Urban", "metro": "Urban", "city": "Urban", "semiurban": "Semiurban",
         "suburban": "Semiurban", "town": "Semiurban", "rural": "Rural", "village": "Rural"}
_GENDER = {"male": "Male", "m": "Male", "man": "Male", "female": "Female", "f": "Female",
           "woman": "Female", "other": "Other", "nonbinary": "Other", "transgender": "Other"}
_EDU = {"graduate": "Graduate", "notgraduate": "Not Graduate", "undergraduate": "Not Graduate",
        "nongraduate": "Not Graduate", "postgraduate": "Graduate", "highschool": "Not Graduate"}
_EMP = {"salaried": "Salaried", "salary": "Salaried", "employed": "Salaried", "private": "Salaried",
        "government": "Government", "govt": "Government", "psu": "Government", "publicsector": "Government",
        "selfemployed": "Self-employed", "business": "Self-employed", "businessowner": "Self-employed",
        "professional": "Self-employed", "freelancer": "Self-employed", "freelance": "Self-employed",
        "gig": "Self-employed", "contract": "Contract", "contractor": "Contract", "retired": "Retired",
        "pensioner": "Retired", "unemployed": "Unemployed"}
_PURPOSE = {"home": "Home", "house": "Home", "housing": "Home", "homeloan": "Home", "homepurchase": "Home",
            "flatpurchase": "Home", "mortgage": "Home", "personal": "Personal", "personalloan": "Personal",
            "wedding": "Personal", "medical": "Personal", "travel": "Personal", "car": "Vehicle",
            "carloan": "Vehicle", "auto": "Vehicle", "vehicle": "Vehicle", "bike": "Vehicle",
            "education": "Education", "educationloan": "Education", "business": "Business",
            "businessloan": "Business", "loanagainstproperty": "Against property", "lap": "Against property"}

FIELDS: list[Field] = [
    Field("loan_id", "Application ID", "text", ("loan id", "application id", "application no", "application number",
          "app id", "applicant id", "customer id", "case id", "reference no", "reference number", "file no", "id", "loan no", "loan number")),
    Field("name", "Applicant name", "text", ("name", "applicant name", "customer name", "borrower name", "full name",
          "borrower", "name of applicant"), "identity"),
    Field("gender", "Gender", "choice", ("gender", "sex"), "protected", _GENDER),
    Field("married", "Married", "flag", ("married", "marital status", "is married"), "protected"),
    Field("dependents", "Dependents", "number", ("dependents", "dependants", "no of dependents", "number of dependents",
          "family dependents", "num dependents")),
    Field("education", "Education", "choice", ("education", "qualification", "education level"), "protected", _EDU),
    Field("self_employed", "Self-employed", "flag", ("self employed", "is self employed")),
    Field("employment", "Employment type", "choice", ("employment type", "employment", "occupation", "occupation type",
          "job type", "employment status", "work type"), "real life", _EMP),
    Field("income", "Monthly income", "money", ("applicant income", "monthly income", "income", "salary", "monthly salary",
          "net salary", "net monthly income", "net income", "take home", "take home salary", "in hand salary",
          "annual income", "yearly income", "annual salary", "ctc", "gross income", "gross monthly income",
          "income monthly", "income annual", "income per month", "income per annum", "salary per month")),
    Field("co_income", "Co-applicant income", "money", ("coapplicant income", "co applicant income", "co borrower income",
          "spouse income", "joint income", "second income", "coapplicant monthly income", "co applicant monthly income",
          "co applicant annual income")),
    Field("loan_amount", "Loan amount", "money", ("loan amount", "amount", "loan amt", "requested amount", "loan requested",
          "amount requested", "principal", "loan value", "loan required", "loan size", "requested loan amount", "loan sought")),
    Field("term", "Loan term", "months", ("loan amount term", "loan term", "term", "tenure", "loan tenure", "tenor",
          "repayment period", "duration", "term months", "tenure months", "tenure years", "term years",
          "loan tenure years", "loan tenure months", "loan period")),
    Field("credit_history", "Credit history clean", "history", ("credit history", "credit record", "repayment history")),
    Field("area", "Property area", "choice", ("property area", "area", "location type", "area type", "region type"),
          "core", _AREA),
    # Real-life parameters: the things that actually hold up a loan.
    Field("cibil", "Credit score", "score", ("cibil", "cibil score", "credit score", "bureau score", "fico", "fico score",
          "experian score", "crif score", "equifax score"), "real life"),
    Field("age", "Age", "years", ("age", "applicant age", "age years", "current age"), "real life"),
    Field("dob", "Date of birth", "date", ("dob", "date of birth", "birth date", "birthdate"), "real life"),
    Field("existing_emi", "Existing EMIs", "money", ("existing emi", "existing emis", "current emi", "monthly obligations",
          "existing obligations", "other emi", "other emis", "total emi", "monthly debt", "existing loan emi",
          "current emis", "obligations", "monthly debt payments"), "real life"),
    Field("property_value", "Property value", "money", ("property value", "collateral value", "asset value", "house value",
          "market value", "property cost", "agreement value", "home value", "property price"), "real life"),
    Field("job_years", "Years in job or business", "years", ("years in job", "job tenure", "work experience", "years employed",
          "employment length", "experience", "years in business", "business vintage", "emp length", "years at current job",
          "experience years", "job stability years", "months in job"), "real life"),
    Field("bounces", "EMI/cheque bounces, last 12 months", "number", ("emi bounces", "bounces", "cheque bounces",
          "nach bounces", "ecs bounces", "bounces 12m", "bounces last 12 months", "check bounces"), "real life"),
    Field("enquiries", "Credit enquiries, last 6 months", "number", ("credit enquiries", "enquiries", "inquiries",
          "credit inquiries", "enquiries 6m", "hard enquiries", "inquiries last 6 months", "recent enquiries",
          "enquiries last 6 months"), "real life"),
    Field("dpd", "Worst days past due, last 24 months", "number", ("dpd", "days past due", "max dpd", "worst dpd",
          "maximum dpd", "max dpd 24m", "delinquency days"), "real life"),
    Field("settled", "Settled or written-off loan", "flag", ("settled", "written off", "settled or written off",
          "loan settled", "write off", "settlement history"), "real life"),
    Field("utilisation", "Credit card use", "percent", ("credit utilisation", "credit utilization", "card utilisation",
          "card utilization", "utilisation", "utilization", "credit card utilisation", "credit card utilization",
          "revolving utilization"), "real life"),
    Field("rent", "Monthly rent that continues", "money", ("rent", "monthly rent", "house rent", "rent paid"), "real life"),
    Field("expenses", "Monthly living costs", "money", ("monthly expenses", "living expenses", "expenses", "household expenses",
          "living costs", "monthly living costs", "monthly spend"), "real life"),
    Field("savings", "Savings available", "money", ("savings", "liquid savings", "bank balance", "liquid assets",
          "emergency fund", "total savings", "savings balance", "cash reserves", "average bank balance"), "real life"),
    Field("bank_credits", "Average monthly bank credits", "money", ("average monthly credits", "bank credits",
          "monthly bank credits", "average bank credits", "verified income", "bank verified income",
          "salary credited"), "real life"),
    Field("rate", "Interest rate", "rate", ("interest rate", "rate of interest", "roi", "rate", "loan rate", "apr"), "real life"),
    Field("purpose", "Loan purpose", "choice", ("purpose", "loan purpose", "loan type", "product", "loan category"),
          "real life", _PURPOSE),
    Field("insured", "Health insurance", "flag", ("health insurance", "medical insurance", "insured", "has insurance",
          "insurance", "mediclaim"), "real life"),
    Field("itr_years", "Years of tax returns filed", "number", ("itr years", "itr filed", "years of itr", "tax returns filed",
          "itr", "tax return years"), "real life"),
    Field("title_clear", "Property papers clear", "flag", ("title clear", "clear title", "property papers clear",
          "property title clear", "property documents clear", "legal clear"), "real life"),
    Field("kyc", "KYC complete", "flag", ("kyc", "kyc complete", "kyc done", "kyc status", "kyc verified"), "real life"),
    Field("phone", "Phone", "text", ("phone", "mobile", "phone number", "mobile number", "contact number", "mobile no",
          "phone no"), "identity"),
    Field("email", "Email", "text", ("email", "email id", "email address", "mail"), "identity"),
    Field("pan", "PAN / tax ID", "text", ("pan", "pan number", "pan no", "pan card", "tax id"), "identity"),
    Field("address", "Address", "text", ("address", "residential address", "current address", "home address"), "identity"),
    Field("property_ref", "Property reference", "text", ("property address", "property id", "survey number", "property ref",
          "property reference", "flat address"), "identity"),
]
BY_KEY = {f.key: f for f in FIELDS}
KEYS = [f.key for f in FIELDS]
PROTECTED = ("gender", "married", "education")
REQUIRED = ("income", "loan_amount")


def squash(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def words(s) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s))
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)  # units are read separately from the raw header
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_ALIAS = {}
for _f in FIELDS:
    for _a in (*_f.aliases, _f.key, _f.label):
        _ALIAS.setdefault(squash(_a), _f.key)
_FUZZY = {a: f.key for f in FIELDS for a in f.aliases if len(a) >= 5}


def match_header(header) -> tuple[str | None, int]:
    """Return (canonical key, confidence 0-100) for a column header."""
    raw = str(header)
    # Nested JSON arrives as "applicant.income"; try the full path, then its tail.
    parts = [p for p in re.split(r"[./>|]", raw) if p.strip()]
    tries = [raw] + [" ".join(parts[-k:]) for k in (2, 1) if len(parts) > k - 1 and len(parts) > 1]
    for i, t in enumerate(tries):
        for cand in (squash(words(t)), squash(t)):
            if cand in _ALIAS:
                return _ALIAS[cand], 100 - 4 * i
        # Header with a trailing unit: "Income INR", "Tenure Yrs", "Salary per annum"
        stripped = re.sub(r"\b(inr|rs|usd|rupees|months?|mths|yrs?|years?|pa|p a|pm|p m|per annum|per month|"
                          r"annual|yearly|monthly|lakhs?|lacs?|crores?|thousands?|in|k|12m|6m|24m)\b", " ", words(t))
        if squash(stripped) in _ALIAS:
            return _ALIAS[squash(stripped)], 94 - 4 * i
    q = words(tries[0])
    if len(q) < 5:
        return None, 0
    hit = process.extractOne(q, _FUZZY.keys(), scorer=fuzz.token_sort_ratio, score_cutoff=86)
    return (_FUZZY[hit[0]], int(hit[1]) - 6) if hit else (None, 0)


# --------------------------------------------------------------------- values
_NULL = {"", "na", "n/a", "nan", "none", "null", "-", "--", "?", "unknown", "not available", "not provided", "tbd", "nat", "<na>"}
_ZERO = {"nil", "zero", "no emi", "no loans"}
_MULT = {"cr": 1e7, "crore": 1e7, "crores": 1e7, "l": 1e5, "lac": 1e5, "lacs": 1e5, "lakh": 1e5, "lakhs": 1e5,
         "k": 1e3, "thousand": 1e3, "thousands": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6}
_NUM = re.compile(r"[-+]?\d[\d,.\u00a0' ]*")


def is_null(v) -> bool:
    if v is None:
        return True
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return True
    if v is pd.NaT or v is pd.NA:
        return True
    return isinstance(v, str) and v.strip().lower() in _NULL


def parse_number(v) -> float:
    """Read 12,50,000 / 1,234.56 / 1.234,56 / (500) / 3+ as a float, NaN if it is not a number."""
    if is_null(v):
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().replace("\u2212", "-")
    if s.lower() in _ZERO:
        return 0.0
    neg = bool(re.match(r"^\(.*\)$", s))
    m = _NUM.search(s)
    if not m:
        return np.nan
    t = re.sub(r"[\s'\u00a0]", "", m.group()).rstrip(",.")
    if re.match(r"^[-+]?\d{1,3}(\.\d{3})+(,\d+)?$", t) and ("," in t or t.count(".") > 1):
        t = t.replace(".", "").replace(",", ".")  # European grouping
    elif re.match(r"^[-+]?\d+,\d{1,2}$", t):
        t = t.replace(",", ".")  # decimal comma
    else:
        t = t.replace(",", "")
    try:
        x = float(t)
    except ValueError:
        return np.nan
    return -abs(x) if neg else x


_ANNUAL = re.compile(r"\b(lpa|ctc|per annum|p\.?\s?a\.?(?![a-z])|annual(ly)?|yearly|per year|/\s?(yr|year|annum))", re.I)
_MONTHLY = re.compile(r"\b(per month|p\.?\s?m\.?(?![a-z])|monthly|/\s?(mo|month))", re.I)


def parse_money(v) -> tuple[float, bool | None]:
    """Return (amount, is_annual). is_annual is None when the text does not say."""
    if is_null(v) or isinstance(v, (int, float, np.integer, np.floating)):
        return parse_number(v), None
    s = str(v).strip()
    x = parse_number(s)
    if np.isnan(x):
        return x, None
    m = re.search(r"\d\s*(crores?|cr|lakhs?|lacs?|lpa|l|k|thousands?|million|mn|m)\b", s, re.I)
    if m:
        unit = m.group(1).lower()
        x *= 1e5 if unit == "lpa" else _MULT[unit]
    annual = True if _ANNUAL.search(s) else False if _MONTHLY.search(s) else None
    return x, annual


def parse_duration(v) -> tuple[float, str | None]:
    """Return (number, unit) with unit 'y', 'm' or None. '2 yrs 6 months' becomes (30, 'm')."""
    if is_null(v) or isinstance(v, (int, float, np.integer, np.floating)):
        return parse_number(v), None
    s = str(v).lower()
    y = re.search(r"([\d.]+)\s*\+?\s*(years?|yrs?|y)\b", s)
    m = re.search(r"([\d.]+)\s*\+?\s*(months?|mths?|mos?|m)\b", s)
    if y and m:
        return float(y.group(1)) * 12 + float(m.group(1)), "m"
    if y:
        return float(y.group(1)), "y"
    if m:
        return float(m.group(1)), "m"
    if re.search(r"<\s*1", s):
        return 0.5, "y"
    return parse_number(s), None


_YES = {"yes", "y", "true", "t", "1", "1.0", "married", "done", "complete", "completed", "verified", "clear", "active", "settled", "writtenoff"}
_NO = {"no", "n", "false", "f", "0", "0.0", "single", "unmarried", "divorced", "widowed", "pending", "incomplete",
       "notdone", "notclear", "disputed", "never", "nil", "none", "notmarried"}


def parse_flag(v):
    if is_null(v):
        return np.nan
    s = squash(v) if not isinstance(v, (int, float, np.integer, np.floating)) else str(int(v))
    return 1.0 if s in _YES else 0.0 if s in _NO else np.nan


def parse_history(v):
    if is_null(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v) if v in (0, 1) else np.nan
    s = squash(v)
    if s in {"1", "10", "good", "clean", "yes", "y", "clear", "excellent", "satisfactory", "nodefault", "nodefaults", "true"}:
        return 1.0
    if s in {"0", "00", "bad", "poor", "no", "n", "default", "defaulted", "defaulter", "adverse", "false", "overdue"}:
        return 0.0
    return np.nan


def parse_choice(v, choices: dict):
    if is_null(v):
        return None
    return choices.get(squash(v))


def age_from_dob(v, today: date | None = None) -> float:
    if is_null(v):
        return np.nan
    s = str(v).strip()
    iso = bool(re.match(r"^\d{4}-\d", s))
    d = pd.to_datetime(s, errors="coerce", dayfirst=not iso)
    if pd.isna(d):
        return np.nan
    t = today or date.today()
    return float(t.year - d.year - ((t.month, t.day) < (d.month, d.day)))
