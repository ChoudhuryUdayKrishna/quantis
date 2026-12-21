"""UI for local experiment persistence and replay."""

import json

import pandas as pd
import streamlit as st

from quantis.database.store import Store, experiments
from quantis.reporting.portfolio import replay
from quantis.strategies.signals import Settings


@st.cache_resource
def local_database() -> Store:
    return Store()


def database() -> Store:
    if not st.session_state.get("public_demo", False):
        return local_database()
    if "demo_archive" not in st.session_state:
        st.session_state.demo_archive = Store("sqlite:///:memory:")
    return st.session_state.demo_archive


def reports_view(
    data: pd.DataFrame,
    source: str,
    basis: str,
    asset: str,
    bars: pd.DataFrame,
    cfg: Settings,
    snapshot: str | None,
) -> None:
    db = database()
    saved = db.portfolio_catalog()
    if saved:
        st.subheader("Portfolio experiments")
        labels = {
            item["id"]: f"{item['created']} / {item['parameters']['method']} / {item['id'][:10]}"
            for item in saved
        }
        selection = st.selectbox("Saved portfolio", list(labels), format_func=labels.get)
        body = db.portfolio_archive(selection)
        st.download_button(
            "Download portfolio ZIP", body, f"{selection}.zip", "application/octet-stream"
        )
        if st.button("Replay portfolio"):
            study = replay(body)
            st.success("Reproduced both equity paths, positions and performance measures.")
            st.dataframe(study.summary())
        st.divider()
    st.subheader("Single-asset archive")
    st.caption(
        "Save the current single-asset strategy, benchmark, risk and robustness results. Save portfolios from Portfolio laboratory → Execution. Stress controls are exploratory."
    )
    if st.button("Save experiment and generate reports", type="primary"):
        with st.spinner("Recording snapshot and calculating robustness…"):
            sid = snapshot or db.snapshot(data, source, basis)
            eid = db.save(sid, asset, cfg, str(bars.index[0].date()), str(bars.index[-1].date()))
            st.session_state.chosen_run = eid
            st.success(f"Saved {eid}")
    runs = sorted(db.catalog(experiments), key=lambda x: x["created"], reverse=True)
    if not runs:
        st.info("No saved experiments yet.")
        return
    st.subheader("Saved experiments")
    labels = {r["id"]: f"{r['created']}  /  {r['asset']}  /  {r['id'][:10]}" for r in runs}
    selected = st.selectbox("Experiment", list(labels), format_func=labels.get, key="chosen_run")
    meta, result, files = db.load(selected)
    st.caption(
        "Archived run · " + meta["parameters"]["strategy"] + f" · {meta['first']} – {meta['last']}"
    )
    a, b, c = st.columns(3)
    a.download_button("Download PDF", files["pdf"], f"{selected}.pdf", "application/pdf")
    b.download_button("Download HTML", files["html"], f"{selected}.html", "text/html")
    c.download_button(
        "Configuration",
        json.dumps(meta, default=str, indent=2),
        f"{selected}.json",
        "application/json",
    )
    st.download_button(
        "Snapshot CSV",
        db.read(meta["source"]).to_csv(index=False),
        f"{meta['source']}.csv",
        "text/csv",
    )
    if st.button("Replay stored inputs"):
        new = db.replay(selected)
        if db.load(new)[1] == result:
            st.success(f"Reproduced all saved metrics and diagnostics. New run {new}")
        else:
            st.warning(f"Results differ. Inspect run {new}.")
    st.json(meta, expanded=False)
    st.json(result, expanded=False)
