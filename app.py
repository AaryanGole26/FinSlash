"""FinSlash: explainable loan decisions from any file. Run with: streamlit run app.py"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from finslash import __version__, charts, fairness, ingest, ledger, links, paths, portfolio, report, schema, stress
from finslash.finance import schedule
from finslash.model import ApprovalModel, features
from finslash.policy import APPROVE, DECLINE, REFER, Policy, decide_many, money, summary_table

ROOT = Path(__file__).parent
PAGES = ["Applications", "One applicant", "Portfolio", "Fairness", "Linked applications", "Decision ledger", "How it was tested", "About"]
WORD = report.WORD
ICON = {APPROVE: ":material/check_circle:", REFER: ":material/person_search:", DECLINE: ":material/cancel:"}
TONE = {APPROVE: "green", REFER: "orange", DECLINE: "red"}
SAMPLES = {"Demo applicants (80, every real-life field)": "samples/demo_applicants.csv", "Original candidates.csv (367)": "datasets/candidates.csv",
           "Bank workbook in lakhs, yearly income": "samples/bank_export_lakhs.xlsx", "Scanned form (image)": "samples/scanned_form.png",
           "Letter in plain sentences": "samples/letter.txt", "Nested JSON": "samples/nested.json", "Zip: applications plus bureau scores": "samples/two_files.zip"}

st.set_page_config(page_title="FinSlash", page_icon=":material/percent:", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.6rem;max-width:1240px}
.fs-mark{font-family:'Familjen Grotesk',sans-serif;font-weight:700;font-size:1.9rem;letter-spacing:-.02em;color:#fff;line-height:1}
.fs-mark b{color:#f47230;font-weight:700;padding:0 .04em}
.verdict{position:relative;overflow:hidden;border-radius:6px;padding:1.15rem 1.4rem;color:#fff;min-height:128px;display:flex;flex-direction:column;justify-content:center}
.verdict::after{content:"";position:absolute;top:-20%;right:-6%;width:34%;height:140%;background:rgba(255,255,255,.13);transform:skewX(-18deg)}
.verdict strong{font-family:'Familjen Grotesk',sans-serif;font-size:2.1rem;line-height:1.1;font-weight:700}
.verdict span{font-size:.98rem;max-width:74%}
.v-APPROVE{background:#0a6b1a}.v-REFER{background:#8a5200}.v-DECLINE{background:#a82223}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:1.55rem}
[data-testid="stMetricLabel"] p{color:#5b6577}
[data-testid="stMetricLabel"] p,[data-testid="stMetricValue"] *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;line-height:1.25}
</style>""", unsafe_allow_html=True)


def md(s) -> str:
    """Text from files is shown as text: neutralise Markdown, LaTeX and HTML."""
    out = str(s)
    for ch in "\\`*_{}[]()#+|~$<>:":
        out = out.replace(ch, "\\" + ch)
    return out


# ------------------------------------------------------------------ cached work
@st.cache_resource(show_spinner="Training the model…")
def get_model() -> ApprovalModel:
    return ApprovalModel.train()


@st.cache_data(show_spinner="Reading files…", ttl=1800, max_entries=20)
def read_files(files, overrides, unit):
    return ingest.load(list(files), dict(overrides), unit)


@st.cache_data(show_spinner="Deciding…", ttl=1800, max_entries=20)
def run_engine(df: pd.DataFrame, pol: Policy):
    ds = decide_many(df, get_model(), pol)
    rings = links.find_rings(df, ds, pol)
    links.apply_rings(rings, ds, pol)
    # Large files get fewer futures each, to stay quick.
    sim = stress.simulate(df, ds, pol, stress.Shocks(paths=2000 if len(df) <= 1000 else 400)) if len(df) else {"npa": np.zeros(0)}
    return ds, summary_table(df, ds) if ds else pd.DataFrame(), sim["npa"], rings


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    return json.loads((ROOT / "finslash/metrics.json").read_text())


# ------------------------------------------------------------------ session
ss = st.session_state
ss.setdefault("files", None)
ss.setdefault("overrides", {})
ss.setdefault("ledger", [])
if "goto" in ss:
    ss["page"] = ss.pop("goto")

with st.sidebar:
    st.markdown("<div class='fs-mark'>Fin<b>/</b>Slash</div>", unsafe_allow_html=True)
    st.caption("Loan decisions with the reasons attached")
    page = st.radio("Page", PAGES, key="page", label_visibility="collapsed")
    with st.expander("Lending rules"):
        cur = st.selectbox("Currency", ["₹", "$", "€", "£"], help="RBI loan-to-value caps apply only to ₹.")
        pol = Policy(
            currency=cur,
            default_rate=st.number_input("Rate when the file has none, %", 1.0, 40.0, Policy.default_rate, 0.25),
            foir_refer=st.slider("Review when EMIs pass this % of income", 30, 70, int(Policy.foir_refer)) * 1.0,
            foir_max=st.slider("Fail when EMIs pass this % of income", 40, 80, int(Policy.foir_max)) * 1.0,
            cibil_good=st.slider("Credit score that passes", 650, 800, Policy.cibil_good, 5),
            cibil_min=st.slider("Credit score that fails below", 500, 720, Policy.cibil_min, 5),
            stress_add=st.slider("Rate rise to survive, points", 0.0, 5.0, Policy.stress_add, 0.5),
            max_age_maturity=st.slider("Oldest age at loan end", 60, 80, Policy.max_age_maturity))
        pol = replace(pol, foir_max=max(pol.foir_max, pol.foir_refer), cibil_min=min(pol.cibil_min, pol.cibil_good))
        unit = st.selectbox("Loan amounts are in", ["auto", "units", "thousands", "lakhs"], help="Auto spots files like the original dataset that write 128 for 128,000.")
    st.caption("Files are read in this app's memory and are not saved to disk or sent to other services.")

demo = ss["files"] is None
files = ss["files"] or [("demo_applicants.csv", (ROOT / "samples/demo_applicants.csv").read_bytes())]
intake, errors = read_files(tuple(files), tuple(sorted(ss["overrides"].items(), key=str)), unit)
A = intake.applicants
decisions, table, npa, rings = run_engine(A, pol)
model = get_model()


def need_data() -> None:
    if not len(A):
        st.info("No applicants loaded yet. Add a file on the Applications page.")
        st.stop()


# ------------------------------------------------------------------ pages
def page_applications():
    st.title("Drop in any file. Get decisions with reasons.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        up = st.file_uploader("Add files: spreadsheets, PDFs, Word, scans and photos, JSON, XML, web pages, emails, databases or zips of these",
                              accept_multiple_files=True, key=f"up{ss.get('upv', 0)}")
        if up:
            got = [(u.name, u.getvalue()) for u in up]
            if got != ss["files"]:
                ss["files"], ss["overrides"] = got, {}
                st.rerun()
    with right:
        pick = st.selectbox("Or try a sample", list(SAMPLES), index=None, placeholder="Choose a sample file")
        if st.button("Load sample", disabled=pick is None):
            p = ROOT / SAMPLES[pick]
            ss["files"], ss["overrides"], ss["upv"] = [(p.name, p.read_bytes())], {}, ss.get("upv", 0) + 1
            st.rerun()
        with st.popover("Paste text instead"):
            txt = st.text_area("Paste a table, a form, an email or a letter", height=180)
            if st.button("Read this text", disabled=not txt.strip()):
                ss["files"], ss["overrides"], ss["upv"] = [("pasted text.txt", txt.encode())], {}, ss.get("upv", 0) + 1
                st.rerun()
    for e in errors:
        st.error(md(e))
    if not len(A):
        return
    if demo:
        st.caption("Showing 80 made-up demo applicants. Add a file to replace them.")
    n = {k: sum(d.outcome == k for d in decisions) for k in (APPROVE, REFER, DECLINE)}
    c = st.columns(5)
    c[0].metric("Applications", f"{len(A):,}")
    c[1].metric("Approve", n[APPROVE])
    c[2].metric("Send to a person", n[REFER])
    c[3].metric("Decline", n[DECLINE])
    c[4].metric("Asked for", money(A["loan_amount"].sum(), cur))

    show = st.segmented_control("Show", ["All", *WORD.values()], default="All", label_visibility="collapsed") or "All"
    t = table.assign(decision=table["decision"].map(WORD), emi=table["emi"].round(), npa=100 * npa)
    if show != "All":
        t = t[t["decision"] == show]
    t = t.reset_index(drop=True)
    if t["name"].isna().all():
        t = t.drop(columns="name")
    st.caption("Select a row to open that applicant.")
    ev = st.dataframe(t, hide_index=True, width="stretch", height=min(430, 38 + 35 * max(len(t), 1)), on_select="rerun", selection_mode="single-row", key=f"tbl{show}{ss.get('tblv', 0)}",
                      column_config={"loan_id": "Application", "name": "Name", "decision": "Decision", "main_reason": "Main reason",
                                     "score": st.column_config.NumberColumn("Score", help="Match with past approvals, 0 to 100. Not a chance of repayment."),
                                     "income": st.column_config.NumberColumn(f"Income a month, {cur}", format="localized"),
                                     "loan_amount": st.column_config.NumberColumn(f"Loan, {cur}", format="localized"),
                                     "term": st.column_config.NumberColumn("Months", format="%d"), "emi": st.column_config.NumberColumn(f"EMI, {cur}", format="localized"),
                                     "foir": st.column_config.NumberColumn("EMIs, % of income", format="%.0f"), "ltv": st.column_config.NumberColumn("Loan, % of property", format="%.0f"),
                                     "to_verify": st.column_config.NumberColumn("To verify", help="Facts missing from the file that must be checked before paying out"),
                                     "npa": st.column_config.NumberColumn("Default risk, %", format="%.1f", help="Share of simulated futures with three missed EMIs within five years")})
    if ev.selection.rows:
        ss["who"], ss["goto"], ss["tblv"] = t["loan_id"].iloc[ev.selection.rows[0]], "One applicant", ss.get("tblv", 0) + 1
        st.rerun()
    full = table.assign(decision=table["decision"].map(WORD), simulated_default_pct=(100 * npa).round(2), reasons=["; ".join(f"{c.name}: {c.detail}" for c in d.reasons) for d in decisions],
                        to_verify=["; ".join(c.name for c in d.conditions) for d in decisions])
    st.download_button("Download all decisions (CSV)", report.safe_csv(full), "finslash_decisions.csv", "text/csv", icon=":material/download:")

    st.subheader("How your file was read")
    for r in intake.read_as:
        st.write(f":material/description: {md(r)}")
    for note in intake.notes:
        st.write(f":material/sync_alt: {md(note)}")
    if len(intake.issues):
        with st.expander(f"Values to look at: {len(intake.issues)}"):
            st.dataframe(intake.issues.rename(columns={"loan_id": "Application", "field": "Field", "problem": "Problem"}), hide_index=True, width="stretch")
    with st.expander("Column matching: check it, or correct it"):
        labels = {f.key: f.label for f in schema.FIELDS}
        back = {v: k for k, v in labels.items()}
        m = intake.mapping.assign(field=intake.mapping["field"].map(labels))
        ed = st.data_editor(m, hide_index=True, width="stretch", disabled=["source", "column", "confidence"], key=f"map{hash(str(m.to_dict()))}",
                            column_config={"source": "File", "column": "Column in the file", "field": st.column_config.SelectboxColumn("Read as", options=sorted(labels.values())),
                                           "confidence": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%d%%")})
        changed = {(r.source, r.column): back.get(r.field) for r, o in zip(ed.itertuples(), m.itertuples())
                   if (r.field if isinstance(r.field, str) else None) != (o.field if isinstance(o.field, str) else None)}
        if changed:
            ss["overrides"] = {**ss["overrides"], **changed}
            st.rerun()


def page_applicant():
    need_data()
    ids = A["loan_id"].tolist()
    if ss.get("who") not in ids:
        ss["who"] = ids[0]
    names = dict(zip(ids, A["name"]))
    who = st.selectbox("Applicant", ids, key="who", format_func=lambda i: f"{i}  {names[i]}" if names.get(i) else i)
    i = ids.index(who)
    a, d = A.iloc[i], decisions[i]
    rec, n, risk = a.to_dict(), d.numbers, npa[i]
    path = paths.path_to_yes(a, d, model, pol)

    left, right = st.columns([5, 7], gap="large")
    with left:
        head = "; ".join(c.name for c in d.reasons[:3]) or ("All supplied facts pass" if d.conditions else "Every check passes")
        st.markdown(f"<div class='verdict v-{d.outcome}'><strong>{WORD[d.outcome]}</strong><span>{escape(head)}</span></div>", unsafe_allow_html=True)
    with right:
        term = f"{a['term'] / 12:g} years" if pd.notna(a["term"]) else "term not given"
        st.markdown(f"#### {md(a['name'] or who)} wants {md(money(a['loan_amount'], cur))} over {term}")
        c = st.columns(4)
        c[0].metric("EMI", money(n["emi"], cur), help=f"At {n['rate']:.2f}% on a reducing balance" + (" (assumed rate)" if n["rate_assumed"] else ""))
        c[1].metric("EMIs, % of income", f"{n['foir']:.0f}%" if np.isfinite(n["foir"]) else "not known")
        c[2].metric("Left each month", money(n["left_over"], cur), help="After EMIs, rent and living costs" + (", with living costs estimated" if n["living_assumed"] else ""))
        c[3].metric("Default risk", f"{100 * risk:.1f}%" if np.isfinite(risk) else "not known", help="Share of simulated five-year futures with three missed EMIs. Based on stated assumptions, not on repayment records.")

    left, right = st.columns([5, 7], gap="large")
    with left:
        st.subheader("What holds it up" if d.reasons else "What still needs proof" if d.conditions else "Nothing holds it up")
        for c in d.reasons:
            st.markdown(f":{'red' if c.status == 'fail' else 'orange'}[{':material/cancel:' if c.status == 'fail' else ':material/error:'} **{'Fail' if c.status == 'fail' else 'Review'}**] {md(c.name)}  \n{md(c.detail)}")
        if d.conditions:
            st.markdown(f":gray[:material/help:] **To verify before paying out:** {md(', '.join(c.name for c in d.conditions))}")
    with right:
        st.subheader("Path to Yes")
        if path["status"] == "approved":
            top = paths.largest_approved_loan(a, d, model, pol)
            st.write(f"Already approved. With nothing else changed, the rules would allow up to about **{md(money(top, cur))}**.")
        elif path["status"] == "incomplete":
            st.write("The file lacks the income, loan amount or term, so no route can be worked out yet.")
        else:
            if path["status"] == "clear_first":
                st.markdown("**First:** no change to the loan fixes these.")
                for c in path["stuck"]:
                    st.markdown(f"- {md(c.name)}: {md(c.fix or c.detail)}")
                st.markdown("**Then:** " + ("any one of these gets approved." if path["options"] else "the loan is approved as asked."))
            elif path["status"] == "options":
                st.markdown("Any one of these turns the answer into an approval. Each was re-run through every check.")
            else:
                st.write("No single change or pair of changes gets this approved.")
                for c in path["stuck"]:
                    st.markdown(f"- {md(c.name)}: {md(c.fix or c.detail)}")
            for o in path["options"][:4]:
                with st.container(border=True):
                    st.markdown(f"**{md(o['text'])}**  \nNew EMI {md(money(o['emi'], cur))}")

    tabs = st.tabs(["Shock Lab", "Repayment", "All checks", "Model's view", "Memo and letter"])
    with tabs[0]:
        shock_lab(a, d, i)
    with tabs[1]:
        repayment(a, n)
    with tabs[2]:
        label = {"pass": "Pass", "refer": "Review", "fail": "Fail", "unknown": "To verify"}
        st.dataframe(pd.DataFrame([{"Check": c.name, "Result": label[c.status], "Detail": c.detail, "Basis": c.source, "What helps": c.fix} for c in d.checks]), hide_index=True, width="stretch")
    with tabs[3]:
        model_view(a, d)
    with tabs[4]:
        memo_tab(rec, d, path, risk)


def shock_lab(a, d, i):
    if not np.isfinite(d.numbers["emi"]) or d.numbers["income"] <= 0:
        st.write("Income, loan amount and term are needed to run the simulation.")
        return
    st.write("The borrower's next five years, played forward 2,000 times with pay rises, job losses, hospital bills and rate changes.")
    c = st.columns(3)
    add = c[0].slider("Interest rate change, points", -2.0, 6.0, 0.0, 0.5)
    job = c[1].slider("Chance of losing a salaried job, % a year", 0, 40, int(100 * stress.Shocks.job_loss_year))
    out = c[2].slider("Months to find new work", 1, 18, int(stress.Shocks.months_out))
    one = A.iloc[[i]].reset_index(drop=True)
    r = stress.simulate(one, [d], pol, stress.Shocks(job_loss_year=job / 100, months_out=float(out)), keep_paths=True, rate_add=add)
    b = stress.breaking_points(a, d, pol)
    m = st.columns(4)
    m[0].metric("Default in 5 years", f"{100 * r['npa'][0]:.1f}%", help="Three missed EMIs, which is 90 days late")
    m[1].metric("Misses at least one EMI", f"{100 * r['missed'][0]:.1f}%")
    m[2].metric("Income can fall by", f"{b['income_drop']:.0f}%", help="Before the household runs short each month")
    m[3].metric("Rate can reach", "already over" if d.numbers["foir"] > pol.foir_max else f"{b['max_rate']:.1f}%" if b["max_rate"] < 59.9 else "60% or more", help=f"Before EMIs pass {pol.foir_max:.0f}% of income")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Chance of having defaulted by each month**")
        st.altair_chart(charts.risk_curve(r["curve"][0]), width="stretch", theme=None)
    with right:
        st.markdown("**Savings over time: the middle future, and 8 in 10 futures**")
        st.altair_chart(charts.buffer_fan(r["fan"]), width="stretch", theme=None)
    st.markdown("**One shock at a time**")
    s = stress.named_scenarios(one, d, pol)
    last = s["Savings last (months)"]
    s["Savings last (months)"] = ["not known" if pd.isna(v) else "not needed" if np.isinf(v) else f"{v:.1f}" for v in last]
    s["Left each month"] = [money(v, cur) for v in s["Left each month"]]
    s["EMIs as % of income"] = ["no income" if pd.isna(v) else f"{v:.0f}%" for v in s["EMIs as % of income"]]
    st.dataframe(s, hide_index=True, width="stretch")
    note = "" if pd.notna(a["savings"]) else f" Savings were not supplied, so the simulation starts from {stress.Shocks.start_buffer_months:.0f} months of outgoings."
    st.caption("This shows how fragile the household is under the settings above. It is not a forecast fitted to real defaults." + note)


def repayment(a, n):
    if not np.isfinite(n["emi"]):
        st.write("The loan amount and term are needed for a schedule.")
        return
    base = schedule(a["loan_amount"], n["rate"], a["term"])
    c = st.columns([2, 3], gap="large")
    with c[0]:
        extra = st.slider("Extra EMIs paid each year", 0, 4, 1)
        plan = schedule(a["loan_amount"], n["rate"], a["term"], extra_yearly=extra * n["emi"])
        saved, early = base["interest"].sum() - plan["interest"].sum(), len(base) - len(plan)
        st.metric("Total interest, as agreed", money(base["interest"].sum(), cur))
        st.metric("Interest saved", money(saved, cur), help="Compared with paying only the normal EMI")
        st.metric("Finished earlier by", f"{early // 12} years {early % 12} months")
    with c[1]:
        st.markdown("**What each year's payments go to**")
        st.altair_chart(charts.repayment(plan, cur), width="stretch", theme=None)


def model_view(a, d):
    x = features(pd.DataFrame([a.to_dict()])).iloc[0]
    ex, base = model.explain(x)
    c = st.columns([2, 3], gap="large")
    with c[0]:
        st.metric("Match with past approvals", f"{100 * d.score:.0f} / 100")
        if d.score_high - d.score_low > 0.02:
            st.write(f"Some inputs are missing. Depending on what they turn out to be, the score could be anywhere from {100 * d.score_low:.0f} to {100 * d.score_high:.0f}.")
        st.write({"approve": "Clearly resembles applications that were approved.", "reject": "Clearly resembles applications that were turned down.",
                  "either": "Could go either way. Past reviewers approved some files like this and turned down others.",
                  "unusual": "Unlike most past files of either kind.",
                  "outside": "The loan size or term is outside what the model was trained on, so its score is not used here."}[d.model_view])
        st.caption("The model can ask for a human look. It cannot decline anyone, and it never sees gender, marital status, education or location.")
    with c[1]:
        st.markdown(f"**Why the score is {100 * d.score:.0f} and not the average of {100 * base:.0f}**")
        st.altair_chart(charts.contributions(ex), width="stretch", theme=None)


def memo_tab(rec, d, path, risk):
    memo = report.memo_html(rec, d, path, risk, pol, model.fingerprint, __version__)
    text = report.letter(rec, d, path, pol)
    c = st.columns([3, 2], gap="large")
    with c[0]:
        st.text_area("Letter to the applicant", text, height=330, key=f"letter{hashlib.md5(text.encode()).hexdigest()}")
        b = st.columns(2)
        b[0].download_button("Download letter", text, f"letter_{schema.squash(d.loan_id)}.txt", icon=":material/mail:")
        b[1].download_button("Download decision memo", memo, f"memo_{schema.squash(d.loan_id)}.html", "text/html", icon=":material/description:")
    with c[1]:
        st.markdown("**Record the final decision**")
        with st.form("record", border=True):
            final = st.selectbox("Final decision", [APPROVE, REFER, DECLINE], index=[APPROVE, REFER, DECLINE].index(d.outcome), format_func=WORD.get)
            by = st.text_input("Decided by")
            why = st.text_input("Reason, if you disagree with FinSlash")
            if st.form_submit_button("Add to ledger", type="primary"):
                if not by.strip():
                    st.error("Enter who is making the decision.")
                elif final != d.outcome and not why.strip():
                    st.error("Give a reason for overriding FinSlash.")
                else:
                    r = ledger.append(ss["ledger"], {"loan_id": d.loan_id, "engine": d.outcome, "final": final, "override": final != d.outcome, "by": by.strip(), "reason": why.strip(),
                                                     "failed_checks": [k.id for k in d.reasons], "input": ledger.input_hash(rec), "model": model.fingerprint, "policy": pol.as_dict(), "version": __version__})
                    st.success(f"Entry {r['seq']} recorded.")


def page_portfolio():
    need_data()
    st.title("Where should the money go?")
    st.write("Set a budget. FinSlash picks the set of loans that earns the most after simulated losses.")
    ok = np.array([d.outcome == APPROVE for d in decisions])
    c = st.columns(4)
    if c[0].toggle("Include files sent to a person", value=False):
        ok |= np.array([d.outcome == REFER for d in decisions])
    ok &= np.isfinite(npa)
    if not ok.any():
        st.info("No loan qualifies under the current rules.")
        return
    demand = float(A["loan_amount"][ok].sum())
    share = c[1].slider("Budget, % of what qualifies", 5, 100, 50, 5)
    cap = c[2].slider("Largest expected loss, % of lending", 0.1, 10.0, 2.0, 0.1)
    fund = c[3].number_input("Your cost of funds, %", 1.0, 20.0, 7.0, 0.25)
    with st.expander("More limits"):
        e1, e2, e3 = st.columns(3)
        area_cap = e1.slider("Most to lend in one property area, %", 20, 100, 100, 5)
        l1 = e2.slider("Loss when a secured loan defaults, %", 5, 90, 30)
        l2 = e3.slider("Loss when an unsecured loan defaults, %", 20, 100, 65)
    sub, rate = table[ok].reset_index(drop=True), np.array([d.numbers["rate"] for d in decisions])[ok]
    aa = A[ok].reset_index(drop=True)
    secured = aa["property_value"].notna().to_numpy() | (aa["purpose"].isna() & aa["area"].notna()).to_numpy()
    e = portfolio.economics(sub, npa[ok], rate, secured, fund, l1, l2)
    budget = demand * share / 100
    where = {int(p): j for j, p in enumerate(np.flatnonzero(ok))}
    same = [[where[i] for i in r["members"] if i in where] for r in rings if r["same_person"]]
    pick = portfolio.allocate(e, budget, cap, aa["area"], area_cap, same)
    f = e[pick]
    if not len(f):
        st.warning("No set of loans fits every limit. Loosen the loss or area limit, or raise the budget.")
        return
    dist = portfolio.loss_distribution(f["npa"].to_numpy(), f["average_balance"].to_numpy(), f["lgd"].to_numpy())
    left_to_spend, by_score = budget, 0.0  # the usual way: best score first, skipping what no longer fits
    for loan, value in e.sort_values("score", ascending=False)[["loan_amount", "value"]].to_numpy():
        if loan <= left_to_spend:
            left_to_spend, by_score = left_to_spend - loan, by_score + value
    m = st.columns(5)
    m[0].metric("Loans funded", f"{len(f)} of {len(e)}")
    m[1].metric("Money lent", money(f["loan_amount"].sum(), cur), help=f"Budget {money(budget, cur)}")
    m[2].metric("Value after losses", money(f["value"].sum(), cur),
                help="Five-year interest margin less simulated losses, before running costs and tax")
    m[3].metric("Average loss", money(dist["expected"], cur))
    m[4].metric("1-in-100 bad outcome", money(dist["var99"], cur), help="Only 1 in 100 simulated futures loses more than this")
    gain = f["value"].sum() - by_score
    if gain > 0:
        st.write(f"That is {md(money(gain, cur))} more than spending the same budget on the highest scores first." + (" At most one loan is funded from each linked group." if same else ""))
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**How bad could it get?**")
        st.write(f"In {100 * (dist['losses'] <= 0).mean():.0f}% of 20,000 simulated futures nobody defaults. The curve shows the rest.")
        st.altair_chart(charts.loss_curve(dist["losses"], dist["var99"], cur), width="stretch", theme=None)
        st.caption("Borrowers are made to default together in bad years (correlation 0.15). Loss is simulated from stated assumptions, not from repayment records.")
    with right:
        st.markdown("**Loans to fund**")
        show = f[["loan_id", "name", "loan_amount", "npa", "value"]].assign(npa=100 * f["npa"], value=f["value"].round()).sort_values("value", ascending=False)
        if show["name"].isna().all():
            show = show.drop(columns="name")
        st.dataframe(show, hide_index=True, width="stretch", height=270, column_config={
            "loan_id": "Application", "name": "Name", "loan_amount": st.column_config.NumberColumn(f"Loan, {cur}", format="localized"),
            "npa": st.column_config.NumberColumn("Default risk, %", format="%.1f"), "value": st.column_config.NumberColumn(f"Value, {cur}", format="localized")})


def page_fairness():
    need_data()
    st.title("Bias Mirror")
    st.write("Every applicant is run again as someone else, with the same money. If who they are changes the answer, it shows here.")
    m = fairness.mirror_test(A, model, pol)
    if len(m):
        flips = int(m["Decisions that changed"].sum())
        (st.success if flips == 0 else st.error)(f"{flips} decisions changed across {int(m['Applicants tested'].sum()):,} swaps.")
        st.dataframe(m, hide_index=True, width="stretch", column_config={"Largest score move": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Zero is expected: the engine never reads these fields. This checks it again on your own data.")
    else:
        st.info("The file has no gender, marital status, education or area column to swap.")
    g = fairness.group_rates(A, decisions)
    st.subheader("Do some groups still get approved less?")
    st.write("Ignoring a trait does not make outcomes equal, because income and credit history differ between groups. This checks results against the 80% rule of thumb.")
    if len(g):
        cols = st.columns(2, gap="large")
        for j, (attr, part) in enumerate(g.groupby("attribute", sort=False)):
            with cols[j % 2]:
                st.markdown(f"**{attr}**")
                st.altair_chart(charts.group_dots(part), width="stretch", theme=None)
        st.caption("Lines show the range the true rate plausibly sits in. Small groups have wide lines.")
        st.dataframe(g.rename(columns={"attribute": "Trait", "group": "Group", "n": "Applicants", "rate": "Approved, %", "ratio": "Against the highest group", "p": "Chance of a gap this big by luck", "reading": "Reading"})
                     .drop(columns=["low", "high"]), hide_index=True, width="stretch",
                     column_config={"Approved, %": st.column_config.NumberColumn(format="%.0f"), "Against the highest group": st.column_config.NumberColumn(format="%.2f"),
                                    "Chance of a gap this big by luck": st.column_config.NumberColumn(format="%.2f")})
    else:
        st.info(f"Each group needs at least {fairness.MIN_GROUP} applicants for a fair comparison.")
    p = fairness.proxy_probe(A)
    if len(p):
        st.subheader("Could the model be guessing traits it was not given?")
        st.write("A second model tries to work out each trait from the four inputs the first one uses. 0.50 is a coin toss and 1.00 is certainty.")
        st.dataframe(p, hide_index=True, width="stretch", column_config={"Guessable from model inputs": st.column_config.NumberColumn(format="%.2f")})


def page_links():
    need_data()
    st.title("Stack Radar")
    st.write("Finds applications that look unrelated but share a phone, PAN, email, address, property or identical finances. Someone taking several loans at once can look safe on each one alone.")
    if not rings:
        st.success(f"No links found across {len(A):,} applications.")
        return
    c = st.columns(3)
    c[0].metric("Linked groups", len(rings))
    c[1].metric("Applications involved", sum(len(r["ids"]) for r in rings))
    c[2].metric("Money asked for", money(sum(r["exposure"] for r in rings), cur))
    for r in rings:
        with st.container(border=True):
            st.markdown(f"**{md(', '.join(f'{x} {y}' if y else x for x, y in zip(r['ids'], r['names'])))}**")
            st.markdown(f"Shared: {md(', '.join(r['reasons']))}. Together they ask for {md(money(r['exposure'], cur))}.")
            if np.isfinite(r["foir_all"]):
                over = r["foir_all"] > pol.foir_max
                st.markdown(f"Alone, the most stretched takes {r['foir_each']:.0f}% of income in EMIs. If this is one person taking every loan, it is **{r['foir_all']:.0f}%**."
                            + (f" :red[:material/warning: {r['approved']} of {len(r['ids'])} would be approved one by one.]" if over and r["approved"] else ""))
    st.caption("A shared detail is a reason to ask, not proof of fraud. Families often share a phone or an address.")


def page_ledger():
    st.title("Decision ledger")
    st.write("Each entry is sealed with the fingerprint of the one before. Change, remove or reorder any entry and the check below fails.")
    chain = ss["ledger"]
    if chain:
        good, msg = ledger.verify(chain)
        (st.success if good else st.error)(msg)
        st.dataframe(pd.DataFrame([{"#": r["seq"], "Time (UTC)": r["time"][:19].replace("T", " "), "Application": r["loan_id"], "FinSlash said": WORD[r["engine"]], "Final": WORD[r["final"]],
                                    "Override": "Yes" if r["override"] else "", "By": r["by"], "Reason": r["reason"], "Fingerprint": r["hash"][:12]} for r in chain]), hide_index=True, width="stretch")
        st.download_button("Download ledger (JSON)", json.dumps(chain, indent=1, ensure_ascii=False), "finslash_ledger.json", "application/json", icon=":material/download:")
        st.caption(f"Entries last only for this session, so download before you leave. To prove later that the whole ledger was not rewritten, note the last fingerprint somewhere separate: {chain[-1]['hash'][:16]}")
    else:
        st.info("No decisions recorded yet. Open an applicant, then use the Memo and letter tab.")
    st.subheader("Check a saved ledger")
    up = st.file_uploader("Ledger file (JSON)", type="json", key="ledger_up")
    if up:
        try:
            good, msg = ledger.verify(json.loads(up.getvalue()))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            good, msg = False, "This is not a readable JSON file."
        (st.success if good else st.error)(msg)


def page_tested():
    m = metrics()
    v, a, g, q = m["v1_audit"], m["v1"], m["auc_gain"], m["conformal"]
    b = m["v2"]
    st.title("How it was tested")
    st.subheader("What version 1 was really doing")
    st.write(f"On {v['candidates']} candidates, version 1's answer matched the credit history column {v['same_as_credit_history']} times out of {v['candidates']}. Setting every income to zero changed "
             f"{v['candidates'] - v['same_with_zero_income']} decisions. And all {v['history_missing_approved']} people whose history was missing were approved, because blanks were filled in as good.")
    st.write("That is why version 2 puts real affordability rules first and uses the model only as a second opinion.")
    st.subheader("The two models on the same held-out data")
    st.dataframe(pd.DataFrame([
        {"Measure": "Ranks an approved file above a rejected one (AUC)", "Version 1": f"{a['auc']:.3f}", "Version 2": f"{b['auc']:.3f}", "Credit history alone": f"{m['history_only']['auc']:.3f}", "Better is": "higher"},
        {"Measure": "Accuracy", "Version 1": f"{100 * a['accuracy']:.1f}%", "Version 2": f"{100 * b['accuracy']:.1f}%", "Credit history alone": f"{100 * m['history_only']['accuracy']:.1f}%", "Better is": "higher"},
        {"Measure": "Accuracy, both outcomes counted equally", "Version 1": f"{100 * a['balanced_accuracy']:.1f}%", "Version 2": f"{100 * b['balanced_accuracy']:.1f}%", "Credit history alone": f"{100 * m['history_only']['balanced_accuracy']:.1f}%", "Better is": "higher"},
        {"Measure": "Error in the score (Brier)", "Version 1": f"{a['brier']:.3f}", "Version 2": f"{b['brier']:.3f}", "Credit history alone": "", "Better is": "lower"}]), hide_index=True, width="stretch")
    st.caption(f"{m['folds']} held-out folds over {m['rows']} past decisions. The AUC gain is {g['mean']:+.3f}, with a 95% range of {g['low']:+.4f} to {g['high']:+.4f} (p = {g['p']:.3f}): "
               "likely real, but this dataset is too small to be certain. Always approving would score "
               f"{100 * m['approved_share']:.1f}% accuracy.")
    c = st.columns(2, gap="large")
    with c[0]:
        st.markdown("**Does a score of 80 mean 80% were approved?**")
        st.altair_chart(charts.calibration(m["calibration"]), width="stretch", theme=None)
        st.caption("Each dot is about 100 applications the model had not seen. On the dashed line, the score is exactly right.")
    with c[1]:
        st.markdown("**Does it know when it does not know?**")
        st.write(f"The model says “approve”, “reject” or “could go either way”. It is set so that the truth falls inside its answer 90% of the time. On data it had not seen, that held for "
                 f"{100 * q['approved_covered']:.1f}% of approved and {100 * q['rejected_covered']:.1f}% of rejected files.")
        st.write(f"The price of that honesty: it answers “either way” for {100 * q['undecided_share']:.0f}% of files.")
    st.subheader("What this cannot tell you")
    st.markdown("- The training data records who was **approved**, not who **repaid**. No score here is a chance of repayment.\n"
                "- Default risk comes from a simulation with assumptions you can change. It ranks households by fragility.\n"
                "- Loan-to-value caps, the 90-day default rule and KYC follow RBI rules. Other thresholds are common lender practice or FinSlash settings, and each check says which.\n"
                "- Use it to support a lending decision. It does not replace a credit officer or a bureau report.")


def page_about():
    st.title("FinSlash")
    st.write("Built by the **3JT Team**, a group working where finance meets technology. The goal is to give lenders and borrowers loan decisions that are clear, quick and backed by data.")
    st.subheader("The 3JT Team")
    team = [("Aaryan Gole", "AI Analyst and Backend Developer", "aaryan.224767101@vcet.edu.in", "+91 93097 44137"), ("Swarup Kakade", "Data Scientist and Backend Developer", "swarup.224837102@vcet.edu.in", "+91 93216 37437"),
            ("Nitish Jha", "Frontend Developer and UI/UX Designer", "nitish.224827101@vcet.edu.in", "+91 73852 08766"), ("Mohd. Ali Jaffari", "AI Analyst and Backend Developer", "mohammedali.224807101@vcet.edu.in", "+91 98929 89796"),
            ("Pradeep Rathod", "Frontend Developer", "pradeep.225167104@vcet.edu.in", "+91 74476 28422")]
    for row in (team[:3], team[3:]):
        for col, (nm, role, mail, tel) in zip(st.columns(3), row):
            col.markdown(f"**{nm}**  \n{role}  \n{mail}  \n{tel}")
    st.subheader("Get in touch")
    st.markdown("Write to aryn.gole@gmail.com or follow [FinSlash on X](https://x.com/finslash).")
    st.caption("Lending made simple. Decisions made smart.")


{"Applications": page_applications, "One applicant": page_applicant, "Portfolio": page_portfolio, "Fairness": page_fairness, "Linked applications": page_links,
 "Decision ledger": page_ledger, "How it was tested": page_tested, "About": page_about}[page]()
