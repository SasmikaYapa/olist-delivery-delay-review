"""Olist dashboard for historical delivery-delay reviews."""

import json
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SCORES = ARTIFACTS / "holdout_scores.csv"
METRICS = ARTIFACTS / "metrics.json"
MODEL = "CatBoost"
RULE = "Shortest-window rule"
MAX_REVIEW = 500
COLORS = ["#3b57d6", "#0a8175"]

CSS = """
<style>
.stApp { background: #f3f6fb; color: #17253d; }
.stAppHeader { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 3.1rem; padding-bottom: 2rem; max-width: 1440px; }
[data-testid="stSidebar"] { background: #fcfdff; border-right: 1px solid #e4eaf4; }
[data-testid="stSidebarContent"] { color: #17253d; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #dce5f2; border-radius: 15px;
  padding: .8rem 1rem; min-height: 108px; }
[data-testid="stMetricLabel"] p { color: #465b77; font-size: .82rem; font-weight: 650; }
[data-testid="stMetricValue"] { color: #142748; font-size: 1.85rem; font-weight: 680; letter-spacing: -.035em; }
.olist-hero { box-sizing: border-box; overflow: hidden; position: relative; border-radius: 20px;
  background: radial-gradient(ellipse at 94% 12%, #2d4a8b 0%, transparent 48%), #101f3d;
  padding: clamp(1.2rem, 3vw, 2.2rem); color: #fff; }
.olist-hero h1 { font-family: inherit; color: #fff; margin: 0; padding: .15rem 0 .35rem;
  font-size: clamp(1.85rem, 4.5vw, 3.3rem); letter-spacing: -.045em; line-height: 1.06; }
.olist-hero p { color: #d4e2ff; margin: 0; font-size: .94rem; }
.olist-hero .hero-meta { margin-top: .95rem; color: #bccef3; font-size: .79rem; }
.olist-panel { background: #fff; color: #182b47; border: 1px solid #dce5f2;
  border-radius: 16px; padding: 1rem 1.15rem; }
.olist-panel .panel-label { font-size: .76rem; color: #4a607e; font-weight: 650; margin: 0 0 .45rem; }
.olist-panel .panel-title { font-size: 1.28rem; line-height: 1.2; letter-spacing: -.028em;
  font-weight: 700; margin: 0 0 .55rem; }
.olist-panel .panel-note { font-size: .82rem; line-height: 1.42; color: #475d7b; margin: 0; }
.olist-bars { margin-top: .9rem; }
.olist-bar-row { display: flex; justify-content: space-between; gap: .5rem; color: #263d5c;
  margin-bottom: .23rem; font-size: .8rem; }
.olist-track { background: #e7edf7; border-radius: 999px; height: 6px; margin-bottom: .7rem; overflow: hidden; }
.olist-fill { height: 100%; border-radius: inherit; }
.olist-scorecard { display: grid; grid-template-columns: 1fr 1fr; gap: .45rem;
  border-top: 1px solid #e4ebf5; padding-top: .7rem; margin-top: .85rem; }
.olist-scorecard div { font-size: .76rem; color: #4a607e; }
.olist-scorecard strong { display: block; color: #172c4d; font-size: 1.08rem; margin-top: .1rem; }
[data-testid="stTabs"] [role="tablist"] { gap: 1.2rem; }
[data-testid="stTabs"] [role="tab"] { color: #41536d; }
[data-testid="stTabs"] [aria-selected="true"] { color: #2948bd; }
[data-testid="stVegaLiteChart"] { background: #fff; border: 1px solid #dce5f2;
  border-radius: 16px; overflow: hidden; }
@media (max-width: 720px) {
  [data-testid="stMainBlockContainer"] { padding-top: 2.4rem; padding-left: .85rem; padding-right: .85rem; }
  .st-key-olist-kpis [data-testid="stHorizontalBlock"] { display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem; }
  .st-key-olist-kpis [data-testid="stColumn"] { width: auto; min-width: 0; }
  [data-testid="stMetric"] { min-height: 94px; padding: .65rem .75rem; }
  [data-testid="stMetricLabel"] p { white-space: normal; }
  [data-testid="stMetricValue"] { font-size: 1.55rem; }
  [data-testid="stTabs"] [role="tablist"] { gap: .65rem; }
}
</style>
"""

st.set_page_config(page_title="Olist · Delivery Delay Review", layout="wide")
st.html(CSS)


@st.cache_data
def load_results(score_version, metrics_version):
    columns = [
        "order_id", "purchase_timestamp", "customer_state", "promised_delivery_days",
        "delivered_late", "model_priority_score", "baseline_priority_score",
    ]
    scores = pd.read_csv(SCORES, usecols=columns, parse_dates=["purchase_timestamp"])
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    return scores, metrics


def chart_style(chart):
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            domain=False, gridColor="#e6edf6", tickColor="#d6e0ee",
            labelColor="#4a607e", titleColor="#29415f", labelPadding=7, titlePadding=10,
        )
        .configure_legend(labelColor="#29415f", titleColor="#29415f")
    )


def review_curve(model_ranking, rule_ranking, capacity):
    max_orders = min(MAX_REVIEW, len(model_ranking))
    counts = pd.DataFrame({
        "Orders reviewed": range(max_orders + 1),
        MODEL: [0, *model_ranking["delivered_late"].head(max_orders).cumsum()],
        RULE: [0, *rule_ranking["delivered_late"].head(max_orders).cumsum()],
    })
    series = counts.melt(
        "Orders reviewed", var_name="Ranking", value_name="Late orders found"
    )
    x = alt.X("Orders reviewed:Q", scale=alt.Scale(domain=[0, max_orders], nice=False))
    y = alt.Y("Late orders found:Q", axis=alt.Axis(tickMinStep=1))
    colors = alt.Color(
        "Ranking:N", scale=alt.Scale(domain=[MODEL, RULE], range=COLORS),
        legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=3),
    )
    base = alt.Chart(series).encode(x=x, y=y, color=colors)
    line = base.mark_line(interpolate="step-after", strokeWidth=2.8)
    tooltip = [
        alt.Tooltip("Ranking:N"),
        alt.Tooltip("Orders reviewed:Q", format=",d"),
        alt.Tooltip("Late orders found:Q", format=",d"),
    ]
    picked = base.transform_filter(alt.datum["Orders reviewed"] == capacity).mark_point(
        filled=True, size=78, stroke="white", strokeWidth=1
    ).encode(tooltip=tooltip)
    marker = alt.Chart(counts.loc[counts["Orders reviewed"] == capacity]).mark_rule(
        stroke="#798da9", strokeDash=[4, 4]
    ).encode(x=x)
    hover = base.mark_circle(size=18, opacity=0.001).encode(tooltip=tooltip)
    return chart_style((line + marker + hover + picked).properties(height=280))


def state_chart(summary, national_rate):
    state_order = summary["State"].tolist()
    rate_limit = max(summary["Late rate"].max(), national_rate) * 1.14
    rate = alt.X("Late rate:Q", scale=alt.Scale(domain=[0, rate_limit]),
                 axis=alt.Axis(format=".0%", tickCount=6))
    bar = alt.Chart(summary).mark_bar(color=COLORS[0], cornerRadiusEnd=4).encode(
        x=rate, y=alt.Y("State:N", sort=state_order, title=None),
        tooltip=[
            alt.Tooltip("State:N"), alt.Tooltip("Orders:Q", format=",d"),
            alt.Tooltip("Late orders:Q", format=",d"), alt.Tooltip("Late rate:Q", format=".2%"),
        ],
    )
    benchmark = alt.Chart(pd.DataFrame({"Late rate": [national_rate]})).mark_rule(
        color="#65809f", strokeDash=[4, 4], strokeWidth=1.5
    ).encode(x=rate, tooltip=[alt.Tooltip("Late rate:Q", title="All states", format=".2%")])
    return chart_style((bar + benchmark).properties(height=max(100, 21 * len(summary))))


def render_insight(capacity, late_count, model_hits, rule_hits, model_ap, rule_ap):
    if model_hits > rule_hits:
        lead = model_hits - rule_hits
        title = f"CatBoost finds {lead:,} more"
    elif rule_hits > model_hits:
        lead = rule_hits - model_hits
        title = f"The rule finds {lead:,} more"
    else:
        title = "Both rankings tie"

    if late_count:
        bars = []
        for name, hits, color in ((MODEL, model_hits, COLORS[0]), (RULE, rule_hits, COLORS[1])):
            capture = hits / late_count
            bars.append(
                f'<div class="olist-bar-row"><span>{name}</span><strong>{capture:.1%}</strong></div>'
                f'<div class="olist-track"><div class="olist-fill" style="width:{capture:.3%};'
                f'background:{color}"></div></div>'
            )
        coverage = '<div class="olist-bars">' + "".join(bars) + "</div>"
        note = f"Share of the {late_count:,} late orders in view that each queue finds."
    else:
        coverage = ""
        note = "This selection has zero late deliveries in the historical test."
    scores = ""
    if model_ap is not None:
        scores = (
            '<div class="olist-scorecard">'
            f'<div>CatBoost average precision<strong>{model_ap:.3f}</strong></div>'
            f'<div>Rule average precision<strong>{rule_ap:.3f}</strong></div></div>'
        )
    st.html(
        '<div class="olist-panel">'
        f'<p class="panel-label">At {capacity:,} reviews</p>'
        f'<p class="panel-title">{title}</p>'
        f'<p class="panel-note">{note}</p>{coverage}{scores}</div>'
    )


if not SCORES.is_file() or not METRICS.is_file():
    st.title("Olist Delivery Delay Review")
    st.info("Run python run_pipeline.py from the project folder, then refresh this page.")
    st.stop()

try:
    scores, metrics = load_results(SCORES.stat().st_mtime_ns, METRICS.stat().st_mtime_ns)
except ValueError:
    st.error("These saved scores use an older format. Run the enhanced CatBoost pipeline, then refresh.")
    st.stop()
if scores.empty:
    st.info("The saved historical test contains zero orders.")
    st.stop()

start_date = pd.Timestamp(metrics["first_holdout_purchase_date"]).strftime("%d %b %Y")
end_date = pd.Timestamp(metrics["last_holdout_purchase_date"]).strftime("%d %b %Y")
st.html(
    '<header class="olist-hero">'
    '<h1>Olist Delivery Delay Review</h1>'
    '<p>Compare two ways to prioritize orders for review.</p>'
    f'<p class="hero-meta">Brazil · Historical test · {escape(start_date)} to {escape(end_date)}'
    ' · Completed deliveries</p></header>'
)

st.sidebar.header("Review settings")
states = sorted(scores["customer_state"].dropna().unique())
selected_states = st.sidebar.multiselect("Customer states", states, placeholder="All states")
view = scores.loc[scores["customer_state"].isin(selected_states)] if selected_states else scores
max_orders = min(MAX_REVIEW, len(scores))
requested = (
    st.sidebar.slider("Orders to review", 1, max_orders, min(50, max_orders))
    if max_orders > 1 else 1
)
capacity = min(requested, len(view))
if capacity < requested:
    st.sidebar.caption(f"This selection contains {capacity:,} orders.")
st.sidebar.caption(f"{metrics['model_name']} compared with the shortest promised delivery window.")

model_ranking = view.sort_values(
    ["model_priority_score", "purchase_timestamp", "order_id"], ascending=[False, True, True]
)
rule_ranking = view.sort_values(["promised_delivery_days", "purchase_timestamp", "order_id"])
model_queue = model_ranking.head(capacity)
rule_queue = rule_ranking.head(capacity)
late_count = int(view["delivered_late"].sum())
model_hits = int(model_queue["delivered_late"].sum())
rule_hits = int(rule_queue["delivered_late"].sum())
model_ap = rule_ap = None
if view["delivered_late"].nunique() == 2:
    model_ap = average_precision_score(view["delivered_late"], view["model_priority_score"])
    rule_ap = average_precision_score(view["delivered_late"], view["baseline_priority_score"])

kpis = st.container(key="olist-kpis").columns(4)
kpis[0].metric("Orders in view", f"{len(view):,}")
kpis[1].metric("Observed late rate", f"{late_count / len(view):.2%}",
               help=f"{late_count:,} completed deliveries arrived after their promised date.")
kpis[2].metric("Late orders found by CatBoost", f"{model_hits:,} / {capacity:,}")
kpis[3].metric("Late orders found by rule", f"{rule_hits:,} / {capacity:,}")

performance, state_view, review = st.tabs(["Review performance", "State breakdown", "Review queue"])
with performance:
    st.subheader("Late deliveries found by review capacity")
    plot, insight = st.columns([2.4, 1], gap="medium")
    with plot:
        st.altair_chart(review_curve(model_ranking, rule_ranking, capacity), width="stretch")
        st.caption("The dashed line marks your review limit. Hover over either curve to see its count.")
    with insight:
        render_insight(capacity, late_count, model_hits, rule_hits, model_ap, rule_ap)
        if model_ap is not None:
            st.caption("Average precision compares ranking quality across review limits in this view.")

with state_view:
    st.subheader("Late deliveries by state")
    minimum = st.selectbox("Minimum orders per state", [1, 10, 25, 50, 100, 250])
    summary = (
        view.groupby("customer_state", as_index=False)["delivered_late"]
        .agg(orders="size", late_orders="sum", late_rate="mean")
        .rename(columns={
            "customer_state": "State", "orders": "Orders",
            "late_orders": "Late orders", "late_rate": "Late rate",
        })
        .sort_values(["Late rate", "Orders"], ascending=False)
    )
    summary = summary.loc[summary["Orders"] >= minimum]
    if summary.empty:
        st.info("No selected states meet the minimum order count.")
    else:
        national_rate = scores["delivered_late"].mean()
        st.altair_chart(state_chart(summary, national_rate), width="stretch")
        st.caption(f"The dashed line marks the {national_rate:.2%} late rate across all states.")
        display_summary = summary.assign(**{"Late rate (%)": summary["Late rate"] * 100}).drop(
            columns="Late rate"
        )
        st.dataframe(
            display_summary, hide_index=True, width="stretch",
            column_config={"Late rate (%)": st.column_config.NumberColumn(format="%.2f%%")},
        )

with review:
    st.subheader("Orders selected for review")
    left, right = st.columns(2)
    ranking = left.radio("Ranking", [MODEL, RULE], horizontal=True)
    outcome = right.selectbox("Actual outcome", ["All outcomes", "Late", "On time"])
    queue = model_queue if ranking == MODEL else rule_queue
    columns = {
        "order_id": "Order ID", "purchase_timestamp": "Purchase time",
        "customer_state": "State", "promised_delivery_days": "Promised days",
        "model_priority_score": "Model score", "delivered_late": "Actual outcome",
    }
    display = queue[list(columns)].rename(columns=columns).copy()
    display.insert(0, "Rank", range(1, len(display) + 1))
    display["Actual outcome"] = display["Actual outcome"].map({0: "On time", 1: "Late"})
    if outcome != "All outcomes":
        display = display.loc[display["Actual outcome"] == outcome]
    st.caption(f"Showing {len(display):,} of {capacity:,} ranked orders. Outcomes are historical.")
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={
            "Purchase time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
            "Model score": st.column_config.NumberColumn(
                help="Higher scores indicate greater review priority.", format="%.3f"
            ),
        },
    )
    st.download_button(
        "Download visible orders", display.to_csv(index=False),
        file_name="olist_review_queue.csv", mime="text/csv", disabled=display.empty,
    )

st.caption("Data source · Olist Brazilian E-Commerce Public Dataset")
