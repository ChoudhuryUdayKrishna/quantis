import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE = "#71aaff"
MINT = "#44d6b1"
RED = "#ff818b"
COLORS = [BLUE, "#ad9cfb", MINT, "#ffbf75", RED]


def plot(fig: go.Figure, height: int = 320, percent: bool = False) -> None:
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=14, b=8, l=5, r=10),
        colorway=COLORS,
        font=dict(color="#9fb1ca", size=12),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0),
        showlegend=len(fig.data) > 1,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(
        gridcolor="#223148", zerolinecolor="#334564", tickformat=".1%" if percent else ",.4~g"
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def lines(
    frame: pd.DataFrame,
    height: int = 320,
    percent: bool = False,
    color: str = BLUE,
    fill: bool = False,
) -> None:
    fig = go.Figure()
    for i, col in enumerate(frame):
        c = COLORS[i] if 0 < i < len(COLORS) else color if not i else None
        fig.add_scatter(
            x=frame.index,
            y=frame[col],
            name=str(col),
            line=dict(color=c, width=1.9 if not i else 1.35),
            fill="tozeroy" if fill and not i else None,
            fillcolor="rgba(242,105,130,.12)" if color == RED else "rgba(92,154,255,.10)",
            hovertemplate="%{y:.2%}" if percent else "%{y:,.2f}",
        )
    plot(fig, height, percent)
