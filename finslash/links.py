"""Stack Radar: find applications that are secretly the same borrower or the same property."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .policy import APPROVE, REFER, Check, Decision, HOUSE, Policy
from . import schema as S

_FREE = {"phone": "phone", "email": "email", "pan": "PAN / tax ID", "address": "address", "property_ref": "property"}


def _norm(k: str, v) -> str | None:
    if S.is_null(v):
        return None
    s = str(v).lower().strip()
    if k == "phone":
        s = re.sub(r"\D", "", s)[-10:]
        return s if len(s) == 10 and len(set(s)) > 2 else None
    if k == "email":
        user, _, host = s.partition("@")
        user = user.split("+")[0]
        if host in ("gmail.com", "googlemail.com"):
            user = user.replace(".", "")  # Gmail ignores dots, so a.b@ and ab@ are one inbox
        return f"{user}@{host}" if host else None
    s = S.squash(s)
    return s if len(s) >= (8 if k in ("address", "property_ref") else 5) else None


def find_rings(df: pd.DataFrame, decisions: list[Decision], pol: Policy) -> list[dict]:
    n = len(df)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    why: list[tuple[int, int, str]] = []

    def join(i, j, reason):
        parent[root(i)] = root(j)
        why.append((i, j, reason))

    for k, label in _FREE.items():
        first: dict[str, int] = {}
        for i, v in enumerate(df[k]):
            t = _norm(k, v)
            if t is None:
                continue
            if t in first:
                join(i, first[t], f"same {label}")
            else:
                first[t] = i
    # The same finances to the last digit, when they are too specific to be chance.
    first = {}
    for i, (a, b, c) in enumerate(df[["income", "co_income", "loan_amount"]].fillna(0).to_numpy()):
        if a and c and (a % 100 or b % 100) and a % 500:
            key = (a, b, c)
            if key in first:
                join(i, first[key], "identical income and loan amount")
            else:
                first[key] = i
    names = df["name"].map(lambda v: " ".join(sorted(S.words(v).split())) if not S.is_null(v) else None).tolist()
    ages = df["age"].tolist()
    if sum(x is not None for x in names) <= 3000:
        for i in range(n):
            for j in range(i):
                if names[i] and names[j] and len(names[i]) >= 7 and pd.notna(ages[i]) and ages[i] == ages[j] and fuzz.ratio(names[i], names[j]) >= 92:
                    join(i, j, "near-identical name and same age")
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        reasons = sorted({r for i, j, r in why if i in g and j in g})
        d = [decisions[i] for i in g]
        person = any("property" not in r and "address" not in r for r in reasons)
        new = np.nansum([x.numbers["emi"] for x in d])
        inc = max(x.numbers["income"] for x in d)
        old = max(x.numbers["existing_emi"] for x in d)
        out.append({"members": g, "ids": [df["loan_id"].iloc[i] for i in g], "names": [df["name"].iloc[i] for i in g], "reasons": reasons,
                    "exposure": float(np.nansum(df["loan_amount"].iloc[g])), "same_person": person,
                    "foir_each": max((x.numbers["foir"] for x in d if np.isfinite(x.numbers["foir"])), default=np.nan),
                    "foir_all": 100 * (old + new) / inc if person and inc > 0 else np.nan,
                    "approved": sum(x.outcome == APPROVE for x in d)})
    return sorted(out, key=lambda r: -r["exposure"])


def apply_rings(rings: list[dict], decisions: list[Decision], pol: Policy) -> None:
    """Send linked applications to a person when, taken together, they break the EMI limit."""
    for r in rings:
        if not (np.isfinite(r["foir_all"]) and r["foir_all"] > pol.foir_max):
            continue
        for i, me in zip(r["members"], r["ids"]):
            d = decisions[i]
            others = ", ".join(x for x in r["ids"] if x != me)
            d.checks.append(Check("linked", "Linked applications", "refer", f"Shares details with {others}. If one person takes every loan, EMIs reach {r['foir_all']:.0f}% of income.",
                                  HOUSE, "Confirm who the applicant is and keep only one of the linked applications."))
            if d.outcome == APPROVE:
                d.outcome = REFER
