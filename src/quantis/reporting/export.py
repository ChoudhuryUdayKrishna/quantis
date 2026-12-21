"""Two renderers consume one completed experiment, with no live data requests."""

from base64 import b64encode
from html import escape
from io import BytesIO

from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from quantis.backtesting.engine import Result
from quantis.statistics.performance import display
from quantis.strategies.signals import HYPOTHESES, Settings


def render(
    meta: dict, origin: dict, cfg: Settings, res: Result, bench: Result, results: dict
) -> dict[str, bytes]:
    m, b, s = results["strategy"], results["benchmark"], results["robustness"]
    fig = Figure(figsize=(8, 2.8), layout="constrained")
    ax = fig.subplots()
    for series, label, color in [(res, "Strategy", "#1c66c5"), (bench, "Buy and hold", "#7855aa")]:
        ax.plot(series.ledger.equity, label=label, color=color, lw=1.1)
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.2)
    ax.set_ylabel("Account value", size=9)
    png = BytesIO()
    fig.savefig(png, format="png", dpi=150)
    title = f"{meta['asset']} / {cfg.strategy}"
    review = "each session" if cfg.interval == 1 else f"every {cfg.interval} sessions"
    method = {
        "Trend": f"Hold when the {cfg.fast}-session mean exceeds the {cfg.window}-session mean. Review {review}.",
        "Reversion": f"Use a {cfg.window}-session z-score. Enter at or below -{cfg.entry} and exit at or above -{cfg.exit}.",
        "Momentum": f"Enter on positive {cfg.window}-session momentum. Hold {cfg.holding} sessions. Review {review}.",
        "Volatility target": f"Divide {cfg.target:.1%} by {cfg.window}-session annualized volatility {review}.",
        "Buy and hold": "Submit a single buy decision on the first close.",
    }[cfg.strategy]
    sections = [
        (
            "Data and hypothesis",
            f"{origin['provider']} / {origin['basis']} OHLCV, recorded {origin['retrieved']}. {meta['first']} to {meta['last']}, {len(res.ledger):,} sessions. "
            + HYPOTHESES[cfg.strategy],
        ),
        (
            "Trading rule",
            method
            + f" Target limit {cfg.cap:.1%}. Buy-and-hold benchmark invests 100% at the second open.",
        ),
        (
            "Execution",
            f"Initial capital {cfg.capital:,.2f}. Decisions at close, fractional fills next observed open. One-way fees {cfg.fee:g} bp, full spread {cfg.spread:g} bp and slippage {cfg.slip:g} bp. Idle cash earns zero. Annual hurdle {cfg.rf:.2%}. {len(res.orders) - len(res.trades)} rejected orders.",
        ),
    ]
    gap = m["Total return"] - b["Total return"]
    score = f"{s['score']:.1f}" if s.get("score") is not None else "N/A"
    robust = s.get("unavailable")
    if robust is None:
        robust = (
            f"Expanding-window selection on {s['parameter']} over {len(s['folds'])} forward folds returned {s['oos']:.2%} compounded. "
            f"Full-period return with 25 extra bp per side was {s['costs']['25']:.2%}. "
            f"The 95% circular block bootstrap range was {s['interval'][0]:.2%} to {s['interval'][1]:.2%} (1,000 draws, 10 sessions per block). "
            f"Experimental survival score {score} / 100. Equal weights for forward return, cost retention, parameter stability, drawdown and positive years."
        )
    findings = [
        (
            "Risk assessment",
            f"Peak-to-trough decline {m['Max drawdown']:.2%}. Historical daily loss at 95% confidence {display('VaR', m['VaR 95%'])}. Average loss in the worst 5% {display('ES', m['Expected shortfall'])}.",
        ),
        ("Robustness", robust),
        (
            "Statistical limits",
            "Annualization assumes 252 sessions. HAC tests zero mean daily active return with five lags. Selection and survivorship can inflate performance. The block bootstrap loses longer dependence. Data gaps can lengthen holding periods. Adjusted bars are synthetic units. Unadjusted runs omit corporate actions. N/A indicates insufficient observations, absent closed episodes or zero denominator.",
        ),
        (
            "Conclusion",
            f"Net performance differed from buy and hold by {100 * gap:+.2f} percentage points over this sample. "
            + (
                "The strategy underperformed on total return."
                if gap < 0
                else "The strategy exceeded the baseline on total return."
                if gap > 0
                else "Both total returns matched."
            )
            + " This comparison cannot establish a persistent edge. Research use only.",
        ),
    ]
    rows = [["Measure", "Strategy", "Buy and hold"]] + [
        [key, display(key, v), display(key, b[key])] for key, v in m.items()
    ]
    stamp = f"QUANTIS   /   {meta['created']}   /   {meta['id']}"

    def prose(items: list) -> str:
        return "".join(f"<h3>{k}</h3><p>{escape(v)}</p>" for k, v in items)

    html = (
        "<!doctype html><meta charset=utf-8><title>QUANTIS Research</title><style>body{max-width:800px;margin:5% auto;padding:1rem;color:#152c46;font:16px/1.5 system-ui}h3,small{color:#245ea9}td{padding:5px 12px;border-bottom:1px solid #dae4f1;text-align:right}td:first-child{text-align:left}tr:first-child{background:#172f50;color:white}table,img{width:100%}</style>"
        + f"<small>{stamp}</small><h1>{escape(title)}</h1>"
        + prose(sections)
        + '<img alt="Equity curves" src="data:image/png;base64,'
        + b64encode(png.getvalue()).decode()
        + '"><table>'
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</table>"
        + prose(findings)
    )
    pdf = BytesIO()
    styles = getSampleStyleSheet()
    styles["Heading2"].textColor = colors.HexColor("#245ea9")
    doc = SimpleDocTemplate(
        pdf,
        pagesize=(612, 792),
        topMargin=40,
        bottomMargin=40,
        leftMargin=50,
        rightMargin=50,
        title=title,
    )

    def blocks(items: list) -> list:
        return [
            p
            for k, v in items
            for p in [Paragraph(k, styles["Heading2"]), Paragraph(escape(v), styles["BodyText"])]
        ]

    table = Table(rows, colWidths=[230, 135, 135], rowHeights=16)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#152c46")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#eef4fa"), colors.white]),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    doc.build(
        [
            Paragraph(stamp, styles["Code"]),
            Spacer(1, 20),
            Paragraph(escape(title), styles["Title"]),
            *blocks(sections),
            Spacer(1, 24),
            Image(BytesIO(png.getvalue()), width=500, height=175),
            *blocks(findings[:1]),
            PageBreak(),
            Paragraph(stamp, styles["Code"]),
            Paragraph("Performance comparison", styles["Heading2"]),
            table,
            *blocks(findings[1:]),
        ]
    )
    return {"html": html.encode(), "pdf": pdf.getvalue()}
