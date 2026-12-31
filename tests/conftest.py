import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finslash import ingest  # noqa: E402
from finslash.model import ApprovalModel  # noqa: E402
from finslash.policy import Policy, decide_many  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return ApprovalModel.train()


@pytest.fixture(scope="session")
def pol():
    return Policy()


@pytest.fixture(scope="session")
def demo():
    intake, errors = ingest.load([("demo.csv", (ROOT / "samples/demo_applicants.csv").read_bytes())])
    assert not errors
    return intake.applicants


@pytest.fixture(scope="session")
def original():
    return ingest.load([("candidates.csv", (ROOT / "datasets/candidates.csv").read_bytes())])[0].applicants


@pytest.fixture(scope="session")
def decided(demo, model, pol):
    return decide_many(demo, model, pol)
