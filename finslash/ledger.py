"""Decision ledger: every entry carries the hash of the one before, so edits show."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

GENESIS = "0" * 64


def _digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def input_hash(applicant: dict) -> str:
    """Fingerprint of the applicant's data. The ledger never stores the data itself."""
    clean = {k: (None if v is None or v != v else v) for k, v in applicant.items()}
    return _digest({k: (float(v) if isinstance(v, (int, float)) else v if v is None else str(v)) for k, v in clean.items()})


def append(chain: list[dict], entry: dict, when: str | None = None) -> dict:
    body = {**entry, "seq": len(chain) + 1, "time": when or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prev": chain[-1]["hash"] if chain else GENESIS}
    rec = {**body, "hash": _digest(body)}
    chain.append(rec)
    return rec


def verify(chain) -> tuple[bool, str]:
    if not isinstance(chain, list) or not all(isinstance(r, dict) for r in chain):
        return False, "This is not a FinSlash ledger."
    prev = GENESIS
    for i, r in enumerate(chain, 1):
        body = {k: v for k, v in r.items() if k != "hash"}
        try:
            good = _digest(body) == r.get("hash")
        except (TypeError, ValueError):
            good = False
        if not good:
            return False, f"Entry {i} was changed after it was written."
        if r.get("prev") != prev or r.get("seq") != i:
            return False, f"An entry before number {i} was removed, added or reordered."
        prev = r["hash"]
    return True, "The one entry is intact." if len(chain) == 1 else f"All {len(chain)} entries are intact."
