import copy
import json
from math import isclose

import numpy as np
import pandas as pd
import pytest

from finslash import fairness, ledger, links, paths, portfolio, report, stress
from finslash.finance import emi, loan_for_emi, schedule
from finslash.model import FEATURES, features
from finslash.policy import APPROVE, DECLINE, REFER, Policy, decide_many, money

RANK = {DECLINE: 0, REFER: 1, APPROVE: 2}


def person(demo, **kw):
    a = demo.iloc[[1]].copy()
    base = dict(income=100000.0, co_income=0.0, loan_amount=2000000.0, term=240.0, cibil=780.0, age=32.0, existing_emi=0.0, property_value=3000000.0, job_years=5.0, bounces=0.0, enquiries=0.0, dpd=0.0,
                settled=0.0, utilisation=20.0, expenses=30000.0, savings=600000.0, bank_credits=100000.0, rate=9.0, purpose="Home", employment="Salaried", self_employed=0.0, title_clear=1.0, kyc=1.0,
                dependents=0.0, rent=np.nan, credit_history=np.nan)
    for k, v in {**base, **kw}.items():
        a[k] = v
    return a


def outcome(a, model, pol):
    return decide_many(a, model, pol)[0]


# --- arithmetic
def test_emi_against_a_hand_checked_value():
    assert emi(5_000_000, 8.9, 180) == pytest.approx(50416.32, abs=0.01)
    assert emi(1200, 0, 12) == 100
    assert loan_for_emi(emi(1e6, 9, 240), 9, 240) == pytest.approx(1e6)


def test_schedule_closes_and_prepaying_saves():
    s = schedule(1e6, 9, 240)
    assert len(s) == 240 and s["principal"].sum() == pytest.approx(1e6) and s["balance"].iloc[-1] < 0.01
    assert s["interest"].sum() == pytest.approx(emi(1e6, 9, 240) * 240 - 1e6, abs=0.01)
    fast = schedule(1e6, 9, 240, extra_yearly=emi(1e6, 9, 240))
    assert len(fast) < 240 and fast["interest"].sum() < s["interest"].sum() and fast["principal"].sum() == pytest.approx(1e6)


# --- rules
def test_a_strong_file_is_approved(demo, model, pol):
    assert outcome(person(demo), model, pol).outcome == APPROVE


@pytest.mark.parametrize("change,want,check", [
    ({"cibil": 600.0}, DECLINE, "credit"), ({"cibil": 700.0}, REFER, "credit"), ({"cibil": 0.0}, REFER, "credit"), ({"cibil": np.nan}, REFER, "credit"),
    ({"dpd": 95.0}, DECLINE, "dpd"), ({"dpd": 45.0}, REFER, "dpd"), ({"bounces": 1.0}, REFER, "bounces"), ({"bounces": 3.0}, DECLINE, "bounces"), ({"settled": 1.0}, REFER, "settled"),
    ({"existing_emi": 45000.0}, DECLINE, "foir"), ({"existing_emi": 34000.0}, REFER, "foir"), ({"property_value": 2200000.0, "loan_amount": 2000000.0}, DECLINE, "ltv"), ({"title_clear": 0.0}, REFER, "title"),
    ({"age": 51.0}, DECLINE, "age"), ({"age": 45.0}, REFER, "age"), ({"age": 17.0}, DECLINE, "age"), ({"job_years": 0.5}, REFER, "job"), ({"bank_credits": 60000.0}, REFER, "income_match"),
    ({"kyc": 0.0}, REFER, "kyc"), ({"expenses": 90000.0}, DECLINE, "left_over"), ({"income": np.nan}, DECLINE, "income"), ({"loan_amount": np.nan}, REFER, "request"), ({"savings": 1000.0}, REFER, "buffer")])
def test_each_real_life_rule_bites(demo, model, pol, change, want, check):
    d = outcome(person(demo, **change), model, pol)
    assert d.outcome == want and check in {c.id for c in d.reasons}


@pytest.mark.parametrize("loan,cap", [(3000000, 90), (3000001, 80), (7500000, 80), (7500001, 75)])
def test_rbi_loan_to_value_slabs(loan, cap):
    assert Policy().ltv_cap(loan) == cap
    assert Policy(currency="$").ltv_cap(loan) == 80


def test_missing_facts_become_conditions_not_passes(demo, model, pol):
    d = outcome(person(demo, existing_emi=np.nan, kyc=np.nan, age=np.nan), model, pol)
    assert {"need_existing_emi", "need_kyc", "need_age"} <= {c.id for c in d.conditions}


def test_missing_history_is_never_assumed_good(original, model, pol):
    blank = original["credit_history"].isna()
    assert blank.sum() == 29
    assert all(d.outcome != APPROVE for d, b in zip(decide_many(original, model, pol), blank) if b)


def test_zero_income_is_never_approved(original, model, pol):
    z = original.assign(income=0.0, co_income=0.0)
    assert all(d.outcome == DECLINE for d in decide_many(z, model, pol, with_range=False))


def test_smaller_loan_never_hurts(demo, original, model, pol):
    for df in (demo, original):
        last = None
        for k in np.linspace(2, 0.1, 25):
            now = np.array([RANK[d.outcome] for d in decide_many(df.assign(loan_amount=df["loan_amount"] * k), model, pol, with_range=False)])
            assert last is None or (now >= last).all()
            last = now


# --- model
def test_shapley_values_add_up(original, model):
    X = features(original)
    for i in (0, 5, 40, 200):
        ex, base = model.explain(X.iloc[i])
        assert isclose(base + ex["effect"].sum(), model.score(X.iloc[[i]])[0], abs_tol=1e-9)


def test_model_does_not_take_protected_traits():
    assert not {"gender", "married", "education", "area"} & set(FEATURES)


def test_score_range_contains_the_score(original, model):
    X = features(original)
    p, (lo, hi) = model.score(X), model.score_range(X)
    assert (lo <= p + 1e-12).all() and (p <= hi + 1e-12).all()


def test_who_you_are_changes_nothing(demo, original, model, pol):
    for df in (demo, original):
        t = fairness.mirror_test(df, model, pol)
        assert len(t) == 4 and t["Decisions that changed"].sum() == 0 and t["Largest score move"].max() == 0


# --- paths, stress, links
def test_every_suggested_path_is_really_approved(demo, decided, model, pol):
    n = 0
    for i, d in enumerate(decided):
        r = paths.path_to_yes(demo.iloc[i], d, model, pol)
        base = paths._cured(demo.iloc[i], d, pol) if r["status"] == "clear_first" else demo.iloc[i]
        for o in r["options"]:
            b = pd.DataFrame([base.to_dict()])
            for k, v in o["change"].items():
                b[k] = v
            assert decide_many(b, model, pol)[0].outcome == APPROVE, o["text"]
            n += 1
    assert n > 20


def test_largest_loan_is_approved(demo, decided, model, pol):
    i = next(i for i, d in enumerate(decided) if d.outcome == APPROVE)
    top = paths.largest_approved_loan(demo.iloc[i], decided[i], model, pol)
    assert top >= demo["loan_amount"].iloc[i]
    assert decide_many(demo.iloc[[i]].assign(loan_amount=top), model, pol)[0].outcome == APPROVE


def test_stress_moves_the_right_way(demo, model, pol):
    def risk(shocks=stress.Shocks(), add=0.0, **kw):
        a = person(demo, **{"savings": 50000.0, "expenses": 45000.0, "loan_amount": 3500000.0, "property_value": 6000000.0, **kw})
        return stress.simulate(a, decide_many(a, model, pol), pol, shocks, rate_add=add)["npa"][0]
    base = risk()
    assert 0 < base < 1
    assert risk(savings=2000000.0) < base < risk(stress.Shocks(job_loss_year=0.3)) and risk(add=4.0) >= base
    assert risk() == base  # same seed, same answer


def test_no_shocks_means_no_default(demo, model, pol):
    calm = stress.Shocks(job_loss_year=0, medical_year=0, rate_volatility=0, paths=50)
    a = person(demo)
    assert stress.simulate(a, decide_many(a, model, pol), pol, calm)["npa"][0] == 0
    broke = person(demo, expenses=95000.0, savings=0.0)
    assert stress.simulate(broke, decide_many(broke, model, pol), pol, calm)["npa"][0] == 1


def test_chunks_do_not_change_the_answer(original, model, pol):
    d = decide_many(original, model, pol, with_range=False)
    s = stress.Shocks(paths=100)
    whole = stress.simulate(original, d, pol, s)["npa"]
    np.testing.assert_array_equal(whole[:10], stress.simulate(original.iloc[:10], d[:10], pol, s)["npa"])


def test_stacked_loans_are_caught_and_sent_to_a_person(demo, model, pol):
    d = decide_many(demo, model, pol)
    rings = links.find_rings(demo, d, pol)
    assert [r["ids"] for r in rings] == [["FS-2612", "FS-2638", "FS-2659"]] and rings[0]["approved"] == 3 and rings[0]["foir_all"] > 80
    links.apply_rings(rings, d, pol)
    assert all(d[i].outcome == REFER for i in rings[0]["members"])
    assert paths.path_to_yes(demo.iloc[rings[0]["members"][0]], d[rings[0]["members"][0]], model, pol)["status"] == "clear_first"


# --- portfolio
def test_allocator_beats_every_other_choice():
    r = np.random.default_rng(3)
    e = pd.DataFrame({"loan_amount": r.uniform(1, 9, 11) * 1e5, "value": r.uniform(-1, 5, 11) * 1e4, "expected_loss": r.uniform(0, 1, 11) * 1e4})
    budget = 2.2e6
    pick = portfolio.allocate(e, budget, 1.5, one_of=[[0, 1, 2]])
    best = 0.0
    for m in range(2 ** 11):
        s = np.array([(m >> k) & 1 for k in range(11)], bool)
        if e["loan_amount"][s].sum() <= budget and e["expected_loss"][s].sum() <= 0.015 * e["loan_amount"][s].sum() + 1e-6 and s[:3].sum() <= 1:
            best = max(best, e["value"][s].sum())
    assert e["value"][pick].sum() == pytest.approx(best, rel=1e-3) and e["loan_amount"][pick].sum() <= budget


def test_loss_simulation_averages_to_the_expected_loss():
    p, x, l = np.full(200, 0.05), np.full(200, 1e5), np.full(200, 0.4)
    d = portfolio.loss_distribution(p, x, l)
    assert d["expected"] == pytest.approx(200 * 0.05 * 4e4) and d["losses"].mean() == pytest.approx(d["expected"], rel=0.03)
    assert d["expected"] < d["var99"] <= d["es99"]


# --- ledger and documents
def test_ledger_catches_edits_removals_and_reordering():
    c = []
    for i in range(4):
        ledger.append(c, {"loan_id": f"L{i}", "final": APPROVE})
    assert ledger.verify(json.loads(json.dumps(c)))[0]
    for bad in (lambda x: x[1].update(final=DECLINE), lambda x: x.pop(2), lambda x: x.reverse(), lambda x: x[0].pop("hash")):
        t = copy.deepcopy(c)
        bad(t)
        assert not ledger.verify(t)[0]
    assert not ledger.verify({"a": 1})[0]


def test_documents_escape_hostile_text(demo, model, pol):
    a = person(demo, name="<script>alert(1)</script>", loan_id="=HYPERLINK(1)", cibil=600.0)
    d = outcome(a, model, pol)
    path = paths.path_to_yes(a.iloc[0], d, model, pol)
    assert "<script>" not in report.memo_html(a.iloc[0].to_dict(), d, path, 0.1, pol, "x", "2")
    assert b"'=HYPERLINK" in report.safe_csv(pd.DataFrame({"id": ["=HYPERLINK(1)"]}))
    assert "Credit score" in report.letter(a.iloc[0].to_dict(), d, path, pol)


def test_money_reads_the_indian_way():
    assert [money(5_000_000), money(12_300_000), money(9500), money(-809), money(5000, "$")] == ["₹50.00 lakh", "₹1.23 crore", "₹9,500", "-₹809", "$5,000"]
