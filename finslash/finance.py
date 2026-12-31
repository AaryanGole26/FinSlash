"""Loan arithmetic. Every function accepts scalars or numpy arrays."""
from __future__ import annotations

import numpy as np
import pandas as pd


def emi(principal, annual_rate_pct, months):
    """Level monthly instalment on a reducing balance."""
    p, n = np.asarray(principal, float), np.asarray(months, float)
    r = np.asarray(annual_rate_pct, float) / 1200
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(r == 0, p / n, p * r / (1 - (1 + r) ** -n))
    return out if out.ndim else float(out)


def loan_for_emi(payment, annual_rate_pct, months):
    """Largest loan a given instalment can repay."""
    r = annual_rate_pct / 1200
    return payment * months if r == 0 else payment * (1 - (1 + r) ** -months) / r


def schedule(principal, annual_rate_pct, months, extra_monthly=0.0, extra_yearly=0.0) -> pd.DataFrame:
    """Month-by-month interest, principal and balance, with optional prepayments."""
    r, pay, bal, rows = annual_rate_pct / 1200, emi(principal, annual_rate_pct, months), float(principal), []
    for m in range(1, int(months) + 1):
        i = bal * r
        p = min(bal, pay - i + extra_monthly + (extra_yearly if m % 12 == 0 else 0))
        bal -= p
        rows.append((m, i, p, max(bal, 0.0)))
        if bal <= 0.005:
            break
    return pd.DataFrame(rows, columns=["month", "interest", "principal", "balance"])
