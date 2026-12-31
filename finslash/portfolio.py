"""Portfolio view: spread a fixed budget over applicants, and see how bad a bad year gets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm

from .finance import emi

HORIZON = 60


def economics(table: pd.DataFrame, npa: np.ndarray, rate: np.ndarray, secured: np.ndarray, funding: float, lgd_secured: float, lgd_unsecured: float) -> pd.DataFrame:
    """Five-year interest margin less simulated loss, per loan."""
    loan, term = table["loan_amount"].to_numpy(float), table["term"].to_numpy(float)
    r = rate / 1200
    pay = emi(loan, rate, term)
    avg = np.zeros_like(loan)
    for t in range(HORIZON):
        grow = (1 + r) ** t
        avg += np.where(t < term, np.maximum(loan * grow - pay * np.where(r > 0, (grow - 1) / np.where(r > 0, r, 1), t), 0), 0)
    avg /= HORIZON
    lgd = np.where(secured, lgd_secured, lgd_unsecured) / 100
    margin = avg * (rate - funding) / 100 * HORIZON / 12
    loss = npa * lgd * avg
    out = table.copy()
    out["npa"], out["average_balance"], out["lgd"], out["margin"], out["expected_loss"] = npa, avg, lgd, margin, loss
    out["value"] = margin * (1 - npa) - loss
    return out


def allocate(e: pd.DataFrame, budget: float, max_loss_pct: float, groups: pd.Series | None = None, max_group_pct: float = 100,
             one_of: list[list[int]] | None = None) -> np.ndarray:
    """Choose the set of loans with the highest value within budget, solved as an integer programme.
    `one_of` lists row positions of linked applications, of which at most one may be funded."""
    n = len(e)
    if n == 0:
        return np.zeros(0, bool)
    loan = e["loan_amount"].to_numpy(float)
    scale = loan.max()
    A, ub = [loan / scale], [budget / scale]
    A.append((e["expected_loss"].to_numpy(float) - max_loss_pct / 100 * loan) / scale)
    ub.append(0.0)
    if groups is not None and max_group_pct < 100:
        for g in groups.dropna().unique():
            A.append((((groups == g).to_numpy() * loan) - max_group_pct / 100 * loan) / scale)
            ub.append(0.0)
    for ring in one_of or []:
        A.append(np.isin(np.arange(n), ring).astype(float))
        ub.append(1.0)
    value = e["value"].to_numpy(float) / scale
    res = milp(-value, constraints=LinearConstraint(np.array(A), -np.inf, np.array(ub)), integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": 10, "mip_rel_gap": 1e-4})
    return np.round(res.x).astype(bool) if res.x is not None else np.zeros(n, bool)


def loss_distribution(pd_: np.ndarray, exposure: np.ndarray, lgd: np.ndarray, rho: float = 0.15, sims: int = 20_000, seed: int = 11) -> dict:
    """One-factor Gaussian copula, the same shape as the Basel credit formula: borrowers default together in bad years."""
    if len(pd_) == 0:
        return {"losses": np.zeros(1), "expected": 0.0, "var99": 0.0, "es99": 0.0}
    r = np.random.default_rng(seed)
    cut = norm.ppf(np.clip(pd_, 1e-9, 1 - 1e-9))
    cut = np.where(pd_ <= 0, -np.inf, cut)
    sev = exposure * lgd
    losses = np.empty(sims)
    step = max(1, 4_000_000 // len(pd_))
    for s in range(0, sims, step):
        k = min(step, sims - s)
        z, e = r.standard_normal((k, 1)), r.standard_normal((k, len(pd_)))
        losses[s:s + k] = ((np.sqrt(rho) * z + np.sqrt(1 - rho) * e) < cut) @ sev
    v = float(np.quantile(losses, 0.99))
    return {"losses": losses, "expected": float((pd_ * sev).sum()), "var99": v, "es99": float(losses[losses >= v].mean())}
