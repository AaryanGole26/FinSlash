"""The approval-pattern model: what past reviewers did with similar applications.

It is trained on 614 historical decisions. The label is "approved", not "repaid", so
its output is similarity to past approvals and never a probability of default.
Gender, marital status, education and location are left out. Two constraints hold
everywhere: a clean credit history can never lower the score, and neither can
asking for a smaller loan.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import ingest

FEATURES = ["credit_history", "loan_to_income", "term", "co_share"]
LABELS = {"credit_history": "Credit history", "loan_to_income": "Loan size against income",
          "term": "Loan term", "co_share": "Share of income from co-applicant"}
_MONOTONE = {"credit_history": 1, "loan_to_income": -1, "term": 0, "co_share": 0}
TRAIN_CSV = Path(__file__).resolve().parent.parent / "datasets" / "train.csv"


def new_estimator() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.05, max_depth=3, min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=0, monotonic_cst=[_MONOTONE[f] for f in FEATURES])


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios only, so the model reads rupees and dollars alike. Missing stays missing."""
    total = df["income"].fillna(0) + df["co_income"].fillna(0)
    total = total.where(total > 0)
    hist = df["credit_history"].astype(float)
    if "cibil" in df:  # a bureau score stands in when the yes/no history is absent
        c = df["cibil"].astype(float)
        hist = hist.where(hist.notna(), np.where(c >= 700, 1.0, np.where((c >= 300) & (c < 650), 0.0, np.nan)))
    return pd.DataFrame({"credit_history": hist, "loan_to_income": df["loan_amount"] / total,
                         "term": df["term"], "co_share": df["co_income"].fillna(0) / total}, index=df.index).astype(float)


def training_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    raw = pd.read_csv(TRAIN_CSV)
    intake, errors = ingest.load([("train.csv", TRAIN_CSV.read_bytes())])
    if errors or len(intake.applicants) != len(raw):
        raise RuntimeError(f"training data failed to load: {errors}")
    return features(intake.applicants), raw["Loan_Status"].eq("Y").astype(int), intake.applicants


@dataclass
class ApprovalModel:
    est: HistGradientBoostingClassifier
    oof: np.ndarray  # out-of-fold scores for the training rows
    y: np.ndarray
    background: np.ndarray
    fingerprint: str
    seen: dict  # feature -> (low, high) covered well enough by the training data

    @classmethod
    def train(cls) -> "ApprovalModel":
        X, y, _ = training_data()
        cv = StratifiedKFold(10, shuffle=True, random_state=0)
        oof = cross_val_predict(new_estimator(), X.to_numpy(), y, cv=cv, method="predict_proba")[:, 1]
        est = new_estimator().fit(X.to_numpy(), y)
        bg = X.dropna().sample(120, random_state=0).to_numpy()
        blob = TRAIN_CSV.read_bytes() + repr(sorted(est.get_params().items())).encode() + ",".join(FEATURES).encode()
        return cls(est, oof, y.to_numpy(), bg, hashlib.sha256(blob).hexdigest()[:12],
                   {"loan_to_income": tuple(X["loan_to_income"].quantile([0.01, 0.95])), "term": tuple(X["term"].quantile([0.01, 0.99]))})

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.est.predict_proba(X[FEATURES].to_numpy(dtype=float))[:, 1]

    def in_range(self, X: pd.DataFrame) -> np.ndarray:
        """False where an application is unlike anything the model was trained on."""
        ok = np.ones(len(X), bool)
        for f, (lo, hi) in self.seen.items():
            v = X[f].to_numpy(float)
            ok &= np.isnan(v) | ((v >= lo) & (v <= hi))
        return ok

    def score_range(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest score over what the missing values could turn out to be."""
        x = X[FEATURES].to_numpy(dtype=float)
        lo, hi = self.score(X), self.score(X)
        for i in np.flatnonzero(np.isnan(x).any(axis=1)):
            draws = self.background.copy()
            known = ~np.isnan(x[i])
            draws[:, known] = x[i, known]
            if np.isnan(x[i, 0]):
                draws = np.vstack([draws, draws])
                draws[: len(draws) // 2, 0], draws[len(draws) // 2:, 0] = 0, 1
            p = self.est.predict_proba(draws)[:, 1]
            lo[i], hi[i] = min(p.min(), lo[i]), max(p.max(), hi[i])
        return lo, hi

    def verdict_sets(self, p: np.ndarray, coverage: float = 0.9) -> list[str]:
        """Class-conditional conformal prediction on out-of-fold scores.

        Of applications past reviewers approved, about `coverage` get a set containing
        "approve"; likewise for rejections. "either" means the evidence does not decide.
        """
        cal1, cal0 = 1 - self.oof[self.y == 1], self.oof[self.y == 0]
        p1 = (1 + (cal1[None, :] >= (1 - p)[:, None]).sum(1)) / (len(cal1) + 1)
        p0 = (1 + (cal0[None, :] >= p[:, None]).sum(1)) / (len(cal0) + 1)
        a = 1 - coverage
        names = {(True, False): "approve", (False, True): "reject", (True, True): "either", (False, False): "unusual"}
        return [names[(bool(u > a), bool(v > a))] for u, v in zip(p1, p0)]

    def explain(self, x: pd.Series) -> tuple[pd.DataFrame, float]:
        """Exact Shapley values: every coalition of the features, no sampling.
        They add up to this score minus the average score over the background."""
        v = x[FEATURES].to_numpy(dtype=float)
        k = len(FEATURES)
        coalitions = [frozenset(c) for r in range(k + 1) for c in combinations(range(k), r)]
        blocks = []
        for c in coalitions:
            b = self.background.copy()
            b[:, list(c)] = v[list(c)]
            blocks.append(b)
        p = self.est.predict_proba(np.vstack(blocks))[:, 1].reshape(len(coalitions), -1).mean(1)
        val = dict(zip(coalitions, p))
        phi = [sum(factorial(len(c)) * factorial(k - len(c) - 1) / factorial(k) * (val[c | {i}] - val[c])
                   for c in coalitions if i not in c) for i in range(k)]
        return pd.DataFrame({"feature": [LABELS[f] for f in FEATURES], "effect": phi, "value": v}), float(val[frozenset()])
