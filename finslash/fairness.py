"""Bias Mirror: change who the applicant is, keep the money the same, compare the answer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .model import ApprovalModel, features
from .policy import APPROVE, Decision, Policy, decide_many

GROUPS = {"gender": "Gender", "married": "Marital status", "education": "Education", "area": "Property area"}
MIN_GROUP = 20


def mirror_test(df: pd.DataFrame, model: ApprovalModel, pol: Policy) -> pd.DataFrame:
    swaps = {"gender": {"Male": "Female", "Female": "Male"}, "married": {1.0: 0.0, 0.0: 1.0},
             "education": {"Graduate": "Not Graduate", "Not Graduate": "Graduate"},
             "area": {"Urban": "Rural", "Rural": "Urban", "Semiurban": "Rural"}}
    rows, base = [], decide_many(df, model, pol, with_range=False)
    for k, sw in swaps.items():
        t = df.copy()
        known = t[k].isin(list(sw))
        if not known.any():
            continue
        t[k] = t[k].map(sw).where(known, t[k])
        new = decide_many(t, model, pol, with_range=False)
        idx = np.flatnonzero(known.to_numpy())
        rows.append({"Changed": GROUPS[k], "Applicants tested": len(idx),
                     "Decisions that changed": sum(new[i].outcome != base[i].outcome for i in idx),
                     "Largest score move": max(abs(new[i].score - base[i].score) for i in idx) * 100})
    return pd.DataFrame(rows)


def group_rates(df: pd.DataFrame, decisions: list[Decision]) -> pd.DataFrame:
    ok = np.array([d.outcome == APPROVE for d in decisions])
    rows = []
    for k, name in GROUPS.items():
        g = df[k].map({1.0: "Married", 0.0: "Not married"}) if k == "married" else df[k]
        stats = [(v, ok[(g == v).to_numpy()]) for v in g.dropna().unique()]
        stats = [(v, x) for v, x in stats if len(x) >= MIN_GROUP]
        if len(stats) < 2:
            continue
        top_v, top = max(stats, key=lambda s: s[1].mean())
        for v, x in sorted(stats, key=lambda s: str(s[0])):
            ratio = x.mean() / top.mean() if top.mean() else np.nan
            p = 1.0 if v == top_v else fisher_exact([[x.sum(), len(x) - x.sum()], [top.sum(), len(top) - top.sum()]])[1]
            z, nn, ph = 1.96, len(x), x.mean()
            mid, half = (ph + z * z / (2 * nn)) / (1 + z * z / nn), z * np.sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn)
            rows.append({"attribute": name, "group": str(v), "n": len(x), "rate": 100 * ph, "low": 100 * (mid - half), "high": 100 * (mid + half),
                         "ratio": ratio, "p": p,
                         "reading": "Highest rate" if v == top_v else "Look closer" if ratio < 0.8 and p < 0.05 else "Gap, but could be chance" if ratio < 0.8 else "Within the 80% rule"})
    return pd.DataFrame(rows)


def proxy_probe(df: pd.DataFrame) -> pd.DataFrame:
    """Can the model's own inputs guess a protected trait? 0.5 is a coin toss, 1.0 is certain."""
    X, rows = features(df), []
    for k, pos in {"gender": "Female", "married": 1.0, "education": "Not Graduate"}.items():
        known = df[k].notna()
        y = (df.loc[known, k] == pos).astype(int)
        if y.sum() < 25 or (1 - y).sum() < 25:
            continue
        est = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression())
        auc = cross_val_score(est, X[known], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
        rows.append({"Trait": GROUPS[k], "Guessable from model inputs": auc,
                     "Reading": "Strong stand-in" if auc >= 0.75 else "Some stand-in" if auc >= 0.6 else "Close to a coin toss"})
    return pd.DataFrame(rows)

