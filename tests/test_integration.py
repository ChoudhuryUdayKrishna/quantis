import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from quantis.api import app
from quantis.database.store import Store
from quantis.strategies.signals import Settings


def test_archive_and_replay(tmp_path):
    store = Store(f"sqlite:///{tmp_path}/records.db")
    df = pd.read_csv("data/sample/synthetic.csv").iloc[:320].copy()
    df.loc[15, "open"] = float("nan")
    sid = store.snapshot(df, "Synthetic sample", "Synthetic")
    assert sid == store.snapshot(df, "Synthetic sample", "Synthetic")
    assert store.read(sid).open.isna().sum() == 1
    eid = store.save(sid, "ALPHA", Settings(), df.date.min(), df.date.max())
    _, results, files = store.load(eid)
    assert files["pdf"].startswith(b"%PDF")
    assert eid.encode() in files["html"]
    assert results == store.load(store.replay(eid))[1]


def test_api():
    client = TestClient(app)
    bars = pd.read_csv("data/sample/synthetic.csv").head(5).to_dict("records")
    response = client.post("/backtest", json={"bars": bars})
    assert response.status_code == 200
    assert response.json()["metrics"]["Sharpe"] is None
    assert client.post("/backtest", json={"bars": bars * 2}).status_code == 422


def test_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/app.db")
    ui = AppTest.from_file("app/dashboard.py", default_timeout=90).run()
    assert not ui.exception and len(ui.metric) == 4
    for page in ui.radio[0].options:
        ui.radio[0].set_value(page).run()
        assert not ui.exception and not ui.error, page
        if page == "Research reports":
            ui.button[0].click().run()
            assert not ui.exception and ui.success


def test_cloud_sessions_are_separate(tmp_path, monkeypatch):
    path = tmp_path / "private.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")

    def visit():
        ui = AppTest.from_file("app/cloud.py", default_timeout=90).run()
        assert not ui.exception and len(ui.metric) == 4
        assert "Market source" not in [widget.label for widget in ui.selectbox]
        ui.radio[0].set_value("Research reports").run()
        assert not ui.exception and not ui.error
        return ui

    first = visit()
    first.button[0].click().run()
    assert first.success and not first.exception
    first.run()
    assert any(widget.label == "Experiment" for widget in first.selectbox)
    second = visit()
    assert not any(widget.label == "Experiment" for widget in second.selectbox)
    assert not path.exists()
