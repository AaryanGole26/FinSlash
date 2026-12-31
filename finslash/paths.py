"""Path to Yes: the smallest change that turns a no into a yes.

Every suggestion is found by re-running the full decision engine on the changed
application, so nothing is offered that the engine would not then approve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .finance import emi
from .model import ApprovalModel
from .policy import APPROVE, Decision, Policy, decide_many, money

# Blockers no change to the loan can fix.
_FIXED = {"credit", "dpd", "settled", "bounces", "enquiries", "utilisation", "title", "job", "itr", "income_match", "kyc", "income", "request", "buffer", "linked"}


# What each blocker looks like once dealt with, used to answer "and then what?"
def _cured(a: pd.Series, d: Decision, pol: Policy) -> pd.Series:
    n, b, ids = d.numbers, a.copy(), {c.id for c in d.reasons}
    burn = n["living"] + n["rent"] + n["existing_emi"] + n["emi"]
    cures = {"credit": {"cibil": float(pol.cibil_good), "credit_history": 1.0}, "dpd": {"dpd": 0.0}, "settled": {"settled": 0.0},
             "bounces": {"bounces": 0.0}, "enquiries": {"enquiries": 0.0}, "utilisation": {"utilisation": 30.0}, "title": {"title_clear": 1.0},
             "job": {"job_years": pol.min_business_years, "employment": "Salaried" if a["employment"] == "Unemployed" else a["employment"]},
             "itr": {"itr_years": 2.0}, "income_match": {"bank_credits": n["income"]}, "kyc": {"kyc": 1.0}, "buffer": {"savings": pol.buffer_months * burn}}
    for k in ids & cures.keys():
        for f, v in cures[k].items():
            b[f] = v
    return b


def _variants(a: pd.Series, changes: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([a.to_dict()] * len(changes))
    for i, ch in enumerate(changes):
        for k, v in ch.items():
            df.loc[i, k] = v
    return df


def _approved(a, changes, model, pol) -> np.ndarray:
    return np.array([d.outcome == APPROVE for d in decide_many(_variants(a, changes), model, pol, with_range=False)], bool)


def _round_down(x: float) -> float:
    step = 10 ** max(np.floor(np.log10(max(x, 1))) - 1, 0)
    return float(np.floor(x / step) * step)


def path_to_yes(a: pd.Series, d: Decision, model: ApprovalModel, pol: Policy, _inner: bool = False) -> dict:
    """status is approved, options (change the loan), clear_first (deal with blockers, then maybe
    change the loan), incomplete or blocked."""
    stuck = [c for c in d.reasons if c.id in _FIXED]
    if d.outcome == APPROVE:
        return {"status": "approved", "options": [], "stuck": []}
    if pd.isna(a["loan_amount"]) or pd.isna(a["term"]) or not d.numbers["income"] > 0:
        return {"status": "incomplete", "options": [], "stuck": stuck}
    cur, opts = pol.currency, []
    loan, term, inc = a["loan_amount"], a["term"], d.numbers["income"]
    co = a["co_income"] if pd.notna(a["co_income"]) else 0.0
    old = d.numbers["existing_emi"]

    linked = any(c.id == "linked" for c in d.reasons)  # no change to this loan settles who the borrower is

    def first(changes, text, lever, cost):
        if linked:
            return
        ok = _approved(a, changes, model, pol)
        if ok.any():
            i = int(np.argmax(ok))
            ch = {**{"loan_amount": loan, "term": term}, **changes[i]}
            opts.append({"lever": lever, "text": text(changes[i]), "change": changes[i], "cost": cost(changes[i]),
                         "emi": emi(ch["loan_amount"], d.numbers["rate"], ch["term"])})

    amounts = sorted({_round_down(loan * k) for k in np.linspace(0.98, 0.20, 40)}, reverse=True)
    first([{"loan_amount": v} for v in amounts], lambda c: f"Borrow {money(c['loan_amount'], cur)} instead of {money(loan, cur)}", "Smaller loan",
          lambda c: 1 - c["loan_amount"] / loan)
    terms = [t for t in range(int(term) + 12, 361, 12)]
    if terms:
        first([{"term": float(t)} for t in terms], lambda c: f"Repay over {c['term'] / 12:g} years instead of {term / 12:g}", "Longer term", lambda c: 0.1 + (c["term"] / term - 1) * 0.3)
    shorter = [t for t in range(int(term) - 12, 11, -12)]
    if shorter and any(c.id in ("age", "model") for c in d.reasons):
        first([{"term": float(t)} for t in shorter], lambda c: f"Repay over {c['term'] / 12:g} years instead of {term / 12:g}", "Shorter term", lambda c: 0.1 + (1 - c["term"] / term) * 0.3)
    adds = [_round_down(inc * k) for k in np.linspace(0.15, 1.5, 28)]
    first([{"co_income": co + v} for v in adds], lambda c: f"Add a co-applicant earning {money(c['co_income'] - co, cur)} a month", "Co-applicant", lambda c: 0.25 + (c["co_income"] - co) / inc)
    if old > 0:
        first([{"existing_emi": old * k} for k in np.linspace(0.9, 0, 10)], lambda c: "Close existing loans so their EMIs fall "
              f"from {money(old, cur)} to {money(c['existing_emi'], cur)} a month", "Close a loan", lambda c: 0.2 + (old - c["existing_emi"]) / inc)
    # Pairs, when nothing works alone or when a pair lets the applicant keep clearly more of the loan.
    alone = max((o["change"]["loan_amount"] for o in opts if o["lever"] == "Smaller loan"), default=0.0)
    if alone < loan and not any(o["lever"] != "Smaller loan" for o in opts):
        pairs = [{"loan_amount": v, "term": float(t)} for v in amounts[::2] for t in (terms[::2] + shorter[::2])]
        if old > 0:
            pairs += [{"loan_amount": v, "existing_emi": 0.0} for v in amounts[::2]]
        pairs = sorted((q for q in pairs if q["loan_amount"] >= 1.08 * alone), key=lambda q: (-q["loan_amount"], abs(q.get("term", term) - term)))

        def say(c):
            bits = [f"borrow {money(c['loan_amount'], cur)}"]
            if "term" in c:
                bits.append(f"repay over {c['term'] / 12:g} years instead of {term / 12:g}")
            if "existing_emi" in c:
                bits.append("close every existing loan")
            return " and ".join(bits).capitalize()
        if pairs:
            first(pairs, say, "Two changes", lambda c: 0.15 + 1 - c["loan_amount"] / loan)
    opts.sort(key=lambda o: o["cost"])
    if not opts and stuck and not _inner:
        b = _cured(a, d, pol)
        after = decide_many(_variants(b, [{}]), model, pol, with_range=False)[0]
        nxt = path_to_yes(b, after, model, pol, _inner=True)
        if nxt["status"] in ("approved", "options"):
            return {"status": "clear_first", "options": nxt["options"], "stuck": stuck}
    return {"status": "options" if opts else "blocked", "options": opts, "stuck": stuck}


def largest_approved_loan(a: pd.Series, d: Decision, model: ApprovalModel, pol: Policy) -> float | None:
    """The biggest loan the engine approves for this person with everything else unchanged."""
    if d.outcome != APPROVE:
        return None
    lo, hi = a["loan_amount"], a["loan_amount"]
    for k in (1.25, 1.5, 2, 3, 5, 8):
        if _approved(a, [{"loan_amount": lo * k}], model, pol)[0]:
            hi = lo * k
        else:
            break
    grid = np.linspace(hi, hi * 1.7, 40)[1:]
    ok = _approved(a, [{"loan_amount": g} for g in grid], model, pol)
    n = int(np.argmin(ok)) if not ok.all() else len(ok)
    return float(grid[n - 1]) if n else float(hi)
