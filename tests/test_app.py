from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Applications", "One applicant", "Portfolio", "Fairness", "Linked applications", "Decision ledger", "How it was tested", "About"]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(APP, default_timeout=120).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


@pytest.mark.parametrize("sample", ["datasets/candidates.csv", "samples/letter.txt", "samples/bank_export_lakhs.xlsx"])
def test_pages_survive_sparse_files(sample):
    p = Path(APP).parent / sample
    a = AppTest.from_file(APP, default_timeout=120)
    a.session_state["files"] = [(p.name, p.read_bytes())]
    a.run()
    for page in PAGES:
        a.sidebar.radio[0].set_value(page).run()
        assert not a.exception, page
