"""Decision memo (for the file), letter (for the applicant) and safe table export."""
from __future__ import annotations

from datetime import date
from html import escape

import numpy as np
import pandas as pd

from .policy import APPROVE, DECLINE, Decision, Policy, money

WORD = {"APPROVE": "Approve", "REFER": "Send to a person", "DECLINE": "Decline"}


def safe_csv(df: pd.DataFrame) -> bytes:
    """CSV with formula-looking text defused, so opening it in Excel cannot run anything."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v)
    return out.to_csv(index=False).encode("utf-8-sig")


def _pct(x):
    return f"{x:.0f}%" if np.isfinite(x) else "not known"


def memo_html(a: dict, d: Decision, path: dict, npa: float, pol: Policy, fingerprint: str, version: str) -> str:
    e, n, cur = lambda v: escape(str(v)), d.numbers, pol.currency
    colour = {"APPROVE": "#0a7d1b", "REFER": "#8a5a00", "DECLINE": "#b32425"}[d.outcome]
    checks = "".join(f"<tr><td>{e(c.name)}</td><td class='{c.status}'>{e({'pass': 'Pass', 'refer': 'Review', 'fail': 'Fail', 'unknown': 'To verify'}[c.status])}</td>"
                     f"<td>{e(c.detail)}</td><td>{e(c.source)}</td></tr>" for c in d.checks)
    facts = [("Loan asked for", money(a["loan_amount"], cur)), ("Term", f"{a['term']:.0f} months" if pd.notna(a["term"]) else "not given"), ("Interest rate", f"{n['rate']:.2f}%" + (" (assumed)" if n["rate_assumed"] else "")),
             ("EMI", money(n["emi"], cur)), ("Household income", money(n["income"], cur) + " a month"), ("All EMIs against income", _pct(n["foir"])),
             ("Left after costs", money(n["left_over"], cur) + " a month"), ("Loan against property value", _pct(n["ltv"])), ("Total interest", money(n["total_interest"], cur)),
             ("Simulated chance of default in five years", f"{100 * npa:.1f}%" if np.isfinite(npa) else "not known")]
    steps = "".join(f"<li>{e(c.name)}: {e(c.fix)}</li>" for c in path.get("stuck", []) if c.fix) + "".join(f"<li>{e(o['text'])} (EMI {e(money(o['emi'], cur))})</li>" for o in path.get("options", []))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Decision memo {e(d.loan_id)}</title><style>
body{{font:14px/1.5 "Public Sans",system-ui,sans-serif;color:#14213a;max-width:820px;margin:36px auto;padding:0 20px}}
h1{{font-size:24px;margin:0}}h2{{font-size:16px;margin:26px 0 8px}}.verdict{{color:{colour};font-size:28px;font-weight:700;margin:14px 0 2px}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid #dde3ec;vertical-align:top}}
.fail{{color:#b32425;font-weight:600}}.refer{{color:#8a5a00;font-weight:600}}.pass{{color:#0a7d1b}}.small{{color:#5b6577;font-size:12px}}@media print{{body{{margin:0}}}}</style></head><body>
<h1>FinSlash decision memo</h1><div class="small">{e(d.loan_id)}{' · ' + e(a['name']) if a.get('name') else ''} · {date.today():%d %B %Y}</div>
<div class="verdict">{e(WORD[d.outcome])}</div><div>{e('; '.join(c.name for c in d.reasons) or 'Every rule that could be checked passed.')}</div>
<h2>Key figures</h2><table>{''.join(f'<tr><td>{e(k)}</td><td>{e(v)}</td></tr>' for k, v in facts)}</table>
<h2>Every check</h2><table><tr><th>Check</th><th>Result</th><th>Detail</th><th>Basis</th></tr>{checks}</table>
{f'<h2>What would change the answer</h2><ul>{steps}</ul>' if steps else ''}
<p class="small">Score against past approvals: {100 * d.score:.0f} out of 100. Model {e(fingerprint)}, FinSlash {e(version)}. The simulated chance rests on stated assumptions and is not fitted to repayment data.
A person should review this memo before any lending decision is final.</p></body></html>"""


def letter(a: dict, d: Decision, path: dict, pol: Policy) -> str:
    """Plain letter: the outcome, the real reasons and what to do next."""
    cur, who = pol.currency, a.get("name") or "applicant"
    out = [f"Dear {who},", "", f"Thank you for your application {d.loan_id} for {money(a['loan_amount'], cur)}."]
    if d.outcome == APPROVE:
        out += ["", "Your application meets our lending rules."]
        if d.conditions:
            out += ["Before we can pay out, please send us proof of the following:", ""] + [f"- {c.name}" for c in d.conditions]
    else:
        out += ["", "We cannot approve it as it stands. These are the reasons:" if d.outcome == DECLINE else "A person needs to look at it before we can decide. These are the points to settle:", ""]
        out += [f"- {c.name}: {c.detail}" for c in d.reasons if c.id != "model"] or ["- Your application differs from most that were approved before."]
        steps = [c.fix for c in path.get("stuck", []) if c.fix]
        if steps:
            out += ["", "What you can do:", ""] + [f"- {s}" for s in steps]
        if path.get("options"):
            out += ["", "Once that is done, either of these would meet our rules:" if steps and len(path["options"]) > 1 else "Once that is done, this would meet our rules:" if steps else "This would meet our rules:" if len(path["options"]) == 1 else "Any one of these would meet our rules:", ""]
            out += [f"- {o['text']} (EMI {money(o['emi'], cur)})" for o in path["options"]]
        out += ["", "You may ask for a person to review this decision, and you may correct any detail that is wrong."]
    return "\n".join(out + ["", "Yours sincerely,", "The lending team"])
