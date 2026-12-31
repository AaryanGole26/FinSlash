"""Shock Lab: play the borrower's next five years forward thousands of times.

Each path has pay rises, job losses, medical bills and interest-rate moves. When cash
runs out an EMI is missed; three missed EMIs (90 days) is a non-performing asset
under RBI norms. The probabilities follow from the assumptions below. They are not
fitted to repayment data, because the dataset has none, so read them as a ranking
of how fragile households are and not as a default forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .finance import emi
from .policy import Decision, Policy

CHUNK = 200


@dataclass(frozen=True)
class Shocks:
    months: int = 60
    paths: int = 2000
    seed: int = 7
    job_loss_year: float = 0.06  # chance per year, salaried
    job_loss_contract: float = 0.15
    job_loss_government: float = 0.01
    months_out: float = 5.0  # average time to find work
    selfemp_volatility: float = 0.20  # monthly spread of business income
    raise_year: float = 0.06
    inflation_year: float = 0.05
    medical_year: float = 0.05  # chance per year of a large bill
    medical_cost_months: float = 4.0  # size of that bill, in months of income
    rate_volatility: float = 0.75  # yearly spread of the floating rate, points
    start_buffer_months: float = 2.0  # used when savings are not supplied
    save_share: float = 0.5  # part of any monthly surplus that is really saved
    belt_tighten: float = 0.7  # living costs while out of work


def _draws(s: Shocks):
    r = np.random.default_rng(s.seed)
    shape = (s.months, s.paths)
    return {k: r.random(shape, dtype=np.float32) for k in ("lose", "find", "lose2", "find2", "med")} | \
        {k: r.standard_normal(shape, dtype=np.float32) for k in ("inc", "rate")}


def simulate(df: pd.DataFrame, decisions: list[Decision], pol: Policy, s: Shocks = Shocks(), keep_paths: bool = False,
             rate_add: float = 0.0) -> dict:
    """Run every applicant through the same random futures, so differences come from the applicant."""
    if len(df) > CHUNK:  # keeps memory flat on large files
        parts = [simulate(df.iloc[i:i + CHUNK], decisions[i:i + CHUNK], pol, s, False, rate_add) for i in range(0, len(df), CHUNK)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    col = lambda k: np.array([d.numbers[k] for d in decisions], float)[:, None]  # noqa: E731
    get = lambda k, fill=0.0: df[k].astype(float).fillna(fill).to_numpy()[:, None]  # noqa: E731
    total = col("income")
    inc2 = np.minimum(get("co_income"), total)
    inc1 = total - inc2
    living, rent, old, rate0 = col("living"), col("rent"), col("existing_emi"), col("rate") + rate_add
    term, loan = get("term", np.nan), get("loan_amount", np.nan)
    pay = emi(loan, rate0, term)
    burn = living + rent + old + pay
    sav = df["savings"].astype(float).to_numpy()[:, None]
    cash = np.where(np.isnan(sav), s.start_buffer_months * burn, sav) * np.ones((1, s.paths))
    emp = df["employment"].fillna("Salaried").to_numpy()
    yearly = np.array([{"Self-employed": 0.0, "Government": s.job_loss_government, "Contract": s.job_loss_contract, "Retired": 0.0}.get(e, s.job_loss_year) for e in emp])[:, None]
    lose = 1 - (1 - yearly) ** (1 / 12)
    lose2 = 1 - (1 - s.job_loss_year) ** (1 / 12)
    vol = np.where(emp == "Self-employed", s.selfemp_volatility, 0.0)[:, None]
    insured = (df["insured"].astype(float) == 1).to_numpy()[:, None]
    med = 1 - (1 - s.medical_year) ** (1 / 12)
    find = 1 / s.months_out
    u = _draws(s)
    shape = cash.shape
    out1, out2 = np.zeros(shape, bool), np.zeros(shape, bool)
    bal, rate, owed = loan * np.ones(shape), rate0 * np.ones(shape), np.zeros(shape)
    npa, missed = np.zeros(shape, bool), np.zeros(shape, bool)
    curve, fan = [], []
    pay_now = pay * np.ones(shape)
    for t in range(s.months):
        live = t < term
        out1 = np.where(out1, u["find"][t] > find, u["lose"][t] < lose)
        out2 = np.where(out2, u["find2"][t] > find, u["lose2"][t] < lose2)
        up, infl = (1 + s.raise_year) ** (t / 12), (1 + s.inflation_year) ** (t / 12)
        i1 = inc1 * up * ~out1 * np.maximum(1 + vol * u["inc"][t], 0.1)
        i2 = inc2 * up * ~out2
        nobody = (i1 + i2) < 0.5 * total * up
        cost = living * infl * np.where(nobody, s.belt_tighten, 1.0) + rent * infl + old
        bill = np.where((u["med"][t] < med) & ~insured, s.medical_cost_months * total, 0.0)
        if s.rate_volatility and t and t % 3 == 0:  # floating loans reset every quarter
            rate = np.clip(rate + s.rate_volatility / 2 * u["rate"][t], 4.0, 24.0)
            pay_now = np.where(live, emi(bal, rate, np.maximum(term - t, 1)), 0)
        due = np.where(live, pay_now, 0.0)
        flow = i1 + i2 - cost - bill
        cash = cash + np.where(flow - due > 0, due + (flow - due) * s.save_share, flow)
        # Pay this month's EMI, then any arrears, from what cash there is.
        want = due * (1 + owed)
        can = np.clip(np.floor(np.where(due > 0, np.maximum(cash, 0) / np.maximum(due, 1e-9), 99)), 0, 1 + owed)
        cash = cash - np.where(due > 0, np.minimum(can * due, want), 0)
        cash = np.maximum(cash, -6 * total)  # beyond this the household has stopped borrowing informally
        owed = np.where(due > 0, 1 + owed - can, owed)
        interest = bal * rate / 1200
        bal = np.where(live, np.maximum(bal + interest - due, 0), 0)
        missed |= owed >= 1
        npa |= owed >= 3
        curve.append(npa.mean(1))
        if keep_paths:
            fan.append(np.percentile(cash[0] / np.maximum(burn[0], 1e-9), [10, 50, 90]))
    valid = np.isfinite(pay[:, 0]) & (total[:, 0] > 0)
    res = {"npa": np.where(valid, npa.mean(1), np.nan), "missed": np.where(valid, missed.mean(1), np.nan),
           "curve": np.array(curve).T}
    if keep_paths:
        res["fan"] = np.array(fan)
    return res


def named_scenarios(df1: pd.DataFrame, d: Decision, pol: Policy) -> pd.DataFrame:
    """Plain one-off shocks with exact arithmetic, no randomness."""
    n, a = d.numbers, df1.iloc[0]
    inc = n["income"]
    sav = a["savings"] if pd.notna(a["savings"]) else np.nan
    main = inc - (a["co_income"] if pd.notna(a["co_income"]) else 0)
    pay3 = emi(a["loan_amount"], n["rate"] + 3, a["term"])

    def row(name, income, living=n["living"], pay=n["emi"], one_off=0.0):
        gap = income - living - n["rent"] - n["existing_emi"] - pay
        left = sav - one_off
        if gap < 0:
            lasts = max(left, 0) / -gap
        else:
            lasts = 0.0 if left < 0 else np.inf
        return {"What happens": name, "Left each month": gap,
                "EMIs as % of income": 100 * (n["existing_emi"] + pay) / income if income > 0 else np.nan,
                "Savings last (months)": lasts if np.isfinite(sav) else np.nan}

    bill = 0.0 if a["insured"] == 1 else Shocks.medical_cost_months * inc
    return pd.DataFrame([
        row("Today", inc),
        row("Interest rate rises 3 points", inc, pay=pay3),
        row("Income falls 20%", 0.8 * inc),
        row("Main earner loses the job", inc - main, living=n["living"] * Shocks.belt_tighten),
        row("One more dependent", inc, living=n["living"] + pol.living_per_dependent * inc),
        row("Large hospital bill" + (" (insured)" if a["insured"] == 1 else ""), inc, one_off=bill),
    ])


def breaking_points(a: pd.Series, d: Decision, pol: Policy) -> dict:
    """How far things can move before the household runs short or breaks the EMI limit."""
    n = d.numbers
    inc = n["income"]
    fixed = n["existing_emi"] + n["emi"] + n["rent"] + n["living"]
    lo, hi = n["rate"], 60.0
    f = lambda r: 100 * (n["existing_emi"] + emi(a["loan_amount"], r, a["term"])) / inc  # noqa: E731
    if f(lo) > pol.foir_max:
        rate = lo
    elif f(hi) <= pol.foir_max:
        rate = hi
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) <= pol.foir_max else (lo, mid)
        rate = lo
    return {"income_drop": max(0.0, 100 * (1 - fixed / inc)), "max_rate": rate}
