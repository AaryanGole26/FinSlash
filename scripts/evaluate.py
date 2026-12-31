"""Measure the models honestly and write finslash/metrics.json.

    python scripts/evaluate.py

Both models are scored on the same 100 held-out folds (10-fold, repeated 10 times).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finslash.model import ApprovalModel, new_estimator, training_data  # noqa: E402


def legacy_features(x: pd.DataFrame) -> pd.DataFrame:
    """The version 1 pipeline, including its fill-with-most-common step."""
    x = x.copy()
    x["Dependents"] = x["Dependents"].replace("3+", 3).astype(float)
    maps = {"Gender": {"Male": 1, "Female": 0}, "Married": {"Yes": 1, "No": 0}, "Education": {"Graduate": 0, "Not Graduate": 1},
            "Self_Employed": {"Yes": 1, "No": 0}, "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0}}
    for c, m in maps.items():
        x[c] = x[c].map(m)
    for c in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History", "Loan_Amount_Term"]:
        x[c] = x[c].fillna(x[c].mode()[0])
    for c in ["LoanAmount", "ApplicantIncome", "CoapplicantIncome"]:
        x[c] = x[c].fillna(x[c].median())
    return x.drop(columns=["Loan_ID", "Loan_Status"], errors="ignore").astype(float)


def main():
    raw = pd.read_csv(ROOT / "datasets/train.csv")
    cand = pd.read_csv(ROOT / "datasets/candidates.csv")
    X, y, _ = training_data()
    L, X, y = legacy_features(raw).to_numpy(), X.to_numpy(), y.to_numpy()
    legacy = lambda: LogisticRegression(max_iter=5000)  # noqa: E731
    folds = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=42).split(X, y))
    res = {"v1": [], "v2": [], "history_only": []}
    for tr, te in folds:
        for name, est, D in (("v1", legacy(), L), ("v2", new_estimator(), X)):
            p = est.fit(D[tr], y[tr]).predict_proba(D[te])[:, 1]
            res[name].append((accuracy_score(y[te], p > 0.5), balanced_accuracy_score(y[te], p > 0.5), roc_auc_score(y[te], p), brier_score_loss(y[te], p)))
        h = L[te][:, 9]
        res["history_only"].append((accuracy_score(y[te], h > 0.5), balanced_accuracy_score(y[te], h > 0.5), roc_auc_score(y[te], h), np.nan))
    out = {"rows": len(y), "approved_share": float(y.mean()), "folds": len(folds)}
    for k, v in res.items():
        m = np.nanmean(np.array(v), 0) if k != "history_only" else np.array(v).mean(0)
        out[k] = dict(zip(["accuracy", "balanced_accuracy", "auc", "brier"], [None if np.isnan(z) else round(float(z), 4) for z in m]))
    # Nadeau-Bengio corrected test: repeated folds overlap, so a plain t-test would overstate certainty.
    diff = np.array(res["v2"])[:, 2] - np.array(res["v1"])[:, 2]
    se = np.sqrt((1 / len(diff) + (1 / 9)) * diff.var(ddof=1))
    q = student.ppf(0.975, len(diff) - 1)
    out["auc_gain"] = {"mean": round(float(diff.mean()), 4), "low": round(float(diff.mean() - q * se), 4), "high": round(float(diff.mean() + q * se), 4),
                       "p": round(float(2 * student.sf(abs(diff.mean() / se), len(diff) - 1)), 4)}
    # What version 1 really decided on.
    C = legacy_features(cand)
    v1 = legacy().fit(L, y)
    base = v1.predict(C.to_numpy())
    zero = C.assign(ApplicantIncome=0.0, CoapplicantIncome=0.0)
    out["v1_audit"] = {"candidates": len(C), "same_as_credit_history": int((base == C["Credit_History"]).sum()),
                       "same_with_zero_income": int((v1.predict(zero.to_numpy()) == base).sum()),
                       "history_missing": int(cand["Credit_History"].isna().sum()),
                       "history_missing_approved": int(base[cand["Credit_History"].isna()].sum())}
    m = ApprovalModel.train()
    # Coverage is checked on rows the calibration never saw: split the held-out scores in half, 200 times.
    from dataclasses import replace
    r, cov1, cov0, both = np.random.default_rng(0), [], [], []
    for _ in range(200):
        idx = r.permutation(len(m.y))
        cal, tst = idx[: len(idx) // 2], idx[len(idx) // 2:]
        s = np.array(replace(m, oof=m.oof[cal], y=m.y[cal]).verdict_sets(m.oof[tst]))
        cov1.append(np.isin(s[m.y[tst] == 1], ["approve", "either"]).mean())
        cov0.append(np.isin(s[m.y[tst] == 0], ["reject", "either"]).mean())
        both.append((s == "either").mean())
    out["conformal"] = {"target": 0.9, "approved_covered": round(float(np.mean(cov1)), 4), "rejected_covered": round(float(np.mean(cov0)), 4),
                        "undecided_share": round(float(np.mean(both)), 4)}
    bins = pd.qcut(m.oof, 6, duplicates="drop")
    cal = pd.DataFrame({"p": m.oof, "y": m.y, "b": bins}).groupby("b", observed=True).agg(score=("p", "mean"), approved=("y", "mean"), n=("y", "size"))
    out["calibration"] = [{k: round(float(v), 4) for k, v in r.items()} for r in cal.to_dict("records")]
    out["model_fingerprint"] = m.fingerprint
    (ROOT / "finslash/metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
