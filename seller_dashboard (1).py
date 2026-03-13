"""
Seller Performance Dashboard — Streamlit App (2 pages)
=======================================================
Page 1 : Overview      — KPIs, seller table, charts
Page 2 : Daily Trends  — daily seller counts, rankings, trend selector, heatmap

Run with:
    streamlit run seller_dashboard.py

Requirements:
    pip install streamlit plotly pandas numpy
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Seller Performance Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; }

.kpi-card {
    background: white; border-radius: 10px; padding: 1rem 1.25rem;
    border: 1px solid #E4E7EC; border-top: 3px solid #1D4ED8;
    margin-bottom: 4px;
}
.kpi-card.green  { border-top-color: #15803D; }
.kpi-card.orange { border-top-color: #EA580C; }
.kpi-card.red    { border-top-color: #B91C1C; }
.kpi-card.purple { border-top-color: #6D28D9; }

.kpi-label { font-size: 0.65rem; font-weight: 600; color: #98A2B3;
             letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 6px; }
.kpi-value { font-size: 1.65rem; font-weight: 700; color: #101828;
             line-height: 1; font-family: 'IBM Plex Mono', monospace; }
.kpi-sub   { font-size: 0.68rem; color: #98A2B3; margin-top: 4px; }

.delta-up   { background: #DCFCE7; color: #15803D; border-radius: 4px;
              padding: 2px 6px; font-size: 0.75rem; font-weight: 600; }
.delta-down { background: #FEE2E2; color: #B91C1C; border-radius: 4px;
              padding: 2px 6px; font-size: 0.75rem; font-weight: 600; }
.delta-flat { background: #F1F5F9; color: #64748B; border-radius: 4px;
              padding: 2px 6px; font-size: 0.75rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
METRIC_CONFIG = {
    "ZRTO %":   {"thresh": 1.5,  "risk": True,  "decimals": 2, "color": "#B91C1C"},
    "FAC %":    {"thresh": 70.0, "risk": False, "decimals": 1, "color": "#6D28D9"},
    "Breach %": {"thresh": 10.0, "risk": True,  "decimals": 1, "color": "#EA580C"},
    "Conv %":   {"thresh": 65.0, "risk": False, "decimals": 1, "color": "#1D4ED8"},
}
PALETTE = ["#1D4ED8", "#EA580C", "#15803D", "#6D28D9", "#0891B2"]

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & METRIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["payment_type_norm"] = (
        df["payment_type"].str.upper().map({"COD": "COD", "PREPAID": "Prepaid"})
    )
    df["reporting_date"] = df["reporting_date"].astype(str)
    return df


def safe_div(num, den, scale=100):
    return (num / den * scale) if den else 0


def calculate_summary_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    tv  = df["PHin"].sum()
    cod = df[df["payment_type_norm"] == "COD"]
    pp  = df[df["payment_type_norm"] == "Prepaid"]
    cv, pv = cod["PHin"].sum(), pp["PHin"].sum()
    td  = df["conv_num"].sum()
    pd_ = pp["conv_num"].sum()
    cd  = cod["conv_num"].sum()
    fn  = df["First_attempt_delivered"].sum()
    fd  = df["fac_deno"].sum()
    bn  = df["Breach_Num"].sum()
    bd  = df["Breach_Den"].sum()
    zn  = df["zero_attempt_num"].sum()
    return {
        "Volume":               tv,
        "COD Volume":           cv,
        "Prepaid Volume":       pv,
        "Delivered":            td,
        "COD Share %":          safe_div(cv, tv),
        "Prepaid Share %":      safe_div(pv, tv),
        "Overall Conversion %": safe_div(td, tv),
        "Prepaid Conversion %": safe_div(pd_, pv),
        "COD Conversion %":     safe_div(cd, cv),
        "FAC %":                safe_div(fn, fd),
        "Breach %":             safe_div(bn, bd),
        "ZRTO %":               safe_div(zn, tv),
    }


@st.cache_data
def build_seller_table(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("seller_type").agg(
        PHin=("PHin", "sum"),
        conv_num=("conv_num", "sum"),
        First_attempt_delivered=("First_attempt_delivered", "sum"),
        fac_deno=("fac_deno", "sum"),
        Breach_Num=("Breach_Num", "sum"),
        Breach_Den=("Breach_Den", "sum"),
        zero_attempt_num=("zero_attempt_num", "sum"),
    ).reset_index()

    cod = (
        df[df["payment_type_norm"] == "COD"]
        .groupby("seller_type")
        .agg(cod_vol=("PHin", "sum"), cod_conv=("conv_num", "sum"))
        .reset_index()
    )
    pp = (
        df[df["payment_type_norm"] == "Prepaid"]
        .groupby("seller_type")
        .agg(pp_vol=("PHin", "sum"), pp_conv=("conv_num", "sum"))
        .reset_index()
    )

    r = (
        agg
        .merge(cod, on="seller_type", how="left")
        .merge(pp,  on="seller_type", how="left")
        .fillna(0)
    )
    nan = float("nan")

    r["Overall Conversion %"] = (r["conv_num"]               / r["PHin"].replace(0, nan) * 100).round(2)
    r["COD Conversion %"]     = (r["cod_conv"]               / r["cod_vol"].replace(0, nan) * 100).round(2)
    r["Prepaid Conversion %"] = (r["pp_conv"]                / r["pp_vol"].replace(0, nan) * 100).round(2)
    r["FAC %"]                = (r["First_attempt_delivered"] / r["fac_deno"].replace(0, nan) * 100).round(2)
    r["Breach %"]             = (r["Breach_Num"]             / r["Breach_Den"].replace(0, nan) * 100).round(2)
    r["ZRTO %"]               = (r["zero_attempt_num"]        / r["PHin"].replace(0, nan) * 100).round(2)
    r["COD Share %"]          = (r["cod_vol"]                / r["PHin"].replace(0, nan) * 100).round(2)
    r["Prepaid Share %"]      = (r["pp_vol"]                 / r["PHin"].replace(0, nan) * 100).round(2)

    return r.fillna(0).sort_values("PHin", ascending=False)


@st.cache_data
def build_daily_table(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby(["reporting_date", "seller_type"]).agg(
        PHin=("PHin", "sum"),
        conv_num=("conv_num", "sum"),
        zero_attempt_num=("zero_attempt_num", "sum"),
        First_attempt_delivered=("First_attempt_delivered", "sum"),
        fac_deno=("fac_deno", "sum"),
        Breach_Num=("Breach_Num", "sum"),
        Breach_Den=("Breach_Den", "sum"),
    ).reset_index()

    nan = float("nan")
    daily["ZRTO %"]   = (daily["zero_attempt_num"]        / daily["PHin"].replace(0, nan) * 100).round(2)
    daily["FAC %"]    = (daily["First_attempt_delivered"] / daily["fac_deno"].replace(0, nan) * 100).round(2)
    daily["Breach %"] = (daily["Breach_Num"]              / daily["Breach_Den"].replace(0, nan) * 100).round(2)
    daily["Conv %"]   = (daily["conv_num"]                / daily["PHin"].replace(0, nan) * 100).round(2)

    return daily.fillna(0).sort_values("reporting_date")


def fmt_date(s: str) -> str:
    return f"{s[4:6]}/{s[6:8]}" if len(s) == 8 else s


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📦 Seller Dashboard")
    st.divider()
    data_path = st.text_input("CSV file path", value="7febf8a8c08b66c779f7b45bf5b9a826.csv")
    st.divider()
    st.markdown("### Global Filters")

try:
    raw_df = load_raw(data_path)
except FileNotFoundError:
    st.error(f"File not found: `{data_path}`. Update the path in the sidebar.")
    st.stop()

seller_list = sorted(raw_df["seller_type"].unique())

with st.sidebar:
    selected_sellers = st.multiselect("Seller Types", options=seller_list, default=seller_list)
    payment_filter   = st.radio("Payment Type", ["All", "COD", "Prepaid"], index=0)
    min_vol          = st.slider(
        "Min Volume (PHin)", 0,
        max(1, int(raw_df["PHin"].sum() // max(len(seller_list), 1))),
        0, step=100,
    )
    st.divider()
    st.markdown(
        f"<span style='font-size:0.75rem;color:#98A2B3;'>"
        f"{len(seller_list)} sellers · "
        f"{raw_df['reporting_date'].nunique()} days</span>",
        unsafe_allow_html=True,
    )

# Apply global filters
filtered_df = raw_df[raw_df["seller_type"].isin(selected_sellers)]
if payment_filter != "All":
    filtered_df = filtered_df[filtered_df["payment_type_norm"] == payment_filter]

seller_table = build_seller_table(filtered_df)
seller_table = seller_table[seller_table["PHin"] >= min_vol]
daily_df     = build_daily_table(filtered_df)
overall      = calculate_summary_metrics(filtered_df)

dates   = sorted(daily_df["reporting_date"].unique())
sellers = sorted(daily_df["seller_type"].unique())

# ─────────────────────────────────────────────────────────────────────────────
# PAGE NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
page = st.radio(
    "Page",
    ["📊 Overview", "📈 Daily Trends"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":

    st.markdown(
        f"<div style='font-size:0.82rem;color:#64748B;margin-bottom:12px;'>"
        f"Showing <b>{len(seller_table)}</b> seller types · "
        f"Volume ≥ {min_vol:,} · Payment: {payment_filter}</div>",
        unsafe_allow_html=True,
    )

    # ── KPI Row ───────────────────────────────────────────────────────────────
    kpi_cols = st.columns(7)
    kpis = [
        ("Total Volume",  f"{int(overall.get('Volume', 0)):,}",             "PHin received",     ""),
        ("Delivered",     f"{int(overall.get('Delivered', 0)):,}",          "units delivered",   "green"),
        ("Overall Conv.", f"{overall.get('Overall Conversion %', 0):.1f}%", "conversion rate",   ""),
        ("FAC %",         f"{overall.get('FAC %', 0):.1f}%",               "1st attempt conv",  "orange"),
        ("Breach %",      f"{overall.get('Breach %', 0):.1f}%",            "SLA breaches",      "red"),
        ("ZRTO %",        f"{overall.get('ZRTO %', 0):.2f}%",             "zero-attempt rate", "red"),
        ("COD Share",     f"{overall.get('COD Share %', 0):.1f}%",         "of total volume",   "purple"),
    ]
    for col, (label, val, sub, cls) in zip(kpi_cols, kpis):
        with col:
            st.markdown(
                f'<div class="kpi-card {cls}">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{val}</div>'
                f'<div class="kpi-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Seller Table ──────────────────────────────────────────────────────────
    st.markdown("#### 📋 Seller-wise Metric Breakdown")
    search = st.text_input(
        "Search", placeholder="🔍  Search seller type…", label_visibility="collapsed"
    )

    display_cols = [
        "seller_type", "PHin", "conv_num",
        "Overall Conversion %", "COD Conversion %", "Prepaid Conversion %",
        "FAC %", "Breach %", "ZRTO %", "COD Share %", "Prepaid Share %",
    ]
    disp = seller_table[display_cols].rename(
        columns={"seller_type": "Seller", "PHin": "Volume", "conv_num": "Delivered"}
    )
    if search:
        disp = disp[disp["Seller"].str.upper().str.contains(search.upper())]

    def _color_conv(v):
        if v >= 80: return "background-color:#DCFCE7;color:#166534"
        if v >= 60: return "background-color:#FEF9C3;color:#854D0E"
        return "background-color:#FEE2E2;color:#991B1B"

    def _color_risk(v, lo=5, hi=12):
        if v <= lo: return "background-color:#DCFCE7;color:#166534"
        if v <= hi: return "background-color:#FEF9C3;color:#854D0E"
        return "background-color:#FEE2E2;color:#991B1B"

    styled = (
        disp.style
        .applymap(_color_conv, subset=["Overall Conversion %", "COD Conversion %",
                                        "Prepaid Conversion %", "FAC %"])
        .applymap(_color_risk, subset=["Breach %"])
        .applymap(lambda v: _color_risk(v, lo=1, hi=2.5), subset=["ZRTO %"])
        .format({
            "Volume":               "{:,.0f}",
            "Delivered":            "{:,.0f}",
            "Overall Conversion %": "{:.1f}%",
            "COD Conversion %":     "{:.1f}%",
            "Prepaid Conversion %": "{:.1f}%",
            "FAC %":                "{:.1f}%",
            "Breach %":             "{:.1f}%",
            "ZRTO %":               "{:.2f}%",
            "COD Share %":          "{:.1f}%",
            "Prepaid Share %":      "{:.1f}%",
        })
    )
    st.dataframe(styled, use_container_width=True, height=400)

    st.divider()

    # ── Charts row 1 ──────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    top15  = seller_table.nlargest(15, "PHin")

    with c1:
        st.markdown("#### 📊 Conversion Rates — Top 15 Sellers")
        fig = go.Figure()
        for name, col, color in [
            ("Overall Conv %", "Overall Conversion %", "#1D4ED8"),
            ("COD Conv %",     "COD Conversion %",     "#EA580C"),
            ("Prepaid Conv %", "Prepaid Conversion %", "#15803D"),
        ]:
            fig.add_bar(
                name=name, x=top15["seller_type"], y=top15[col],
                marker_color=color, opacity=0.88,
            )
        fig.update_layout(
            barmode="group", height=340, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=1.08),
            paper_bgcolor="white", plot_bgcolor="white",
            yaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
            xaxis=dict(tickangle=45),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### 🎯 FAC % vs Breach % — Top 15 Sellers")
        fig2 = go.Figure()
        fig2.add_bar(
            name="FAC %",    x=top15["seller_type"], y=top15["FAC %"],
            marker_color="#6D28D9", opacity=0.88,
        )
        fig2.add_bar(
            name="Breach %", x=top15["seller_type"], y=top15["Breach %"],
            marker_color="#B91C1C", opacity=0.88,
        )
        fig2.update_layout(
            barmode="group", height=340, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=1.08),
            paper_bgcolor="white", plot_bgcolor="white",
            yaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
            xaxis=dict(tickangle=45),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Charts row 2 ──────────────────────────────────────────────────────────
    c3, c4 = st.columns(2)
    top20  = seller_table.nlargest(20, "PHin")

    with c3:
        st.markdown("#### 📦 Volume Distribution — Top 20")
        bar_colors = [f"hsl({200 + i * 5}, 65%, 45%)" for i in range(len(top20))]
        fig3 = go.Figure(go.Bar(
            x=top20["PHin"],
            y=top20["seller_type"],
            orientation="h",
            marker_color=bar_colors,
            text=top20["PHin"].apply(lambda x: f"{x:,.0f}"),
            textposition="outside",
            textfont_size=9,
        ))
        fig3.update_layout(
            height=480, margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(gridcolor="#F3F4F6"),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.markdown("#### ⚠️ ZRTO % by Seller — Top 15")
        top_zrto = seller_table.nlargest(15, "PHin").sort_values("ZRTO %", ascending=False)
        zcolors  = [
            "#B91C1C" if z > 3 else "#EA580C" if z > 1.5 else "#15803D"
            for z in top_zrto["ZRTO %"]
        ]
        fig4 = go.Figure(go.Bar(
            x=top_zrto["ZRTO %"],
            y=top_zrto["seller_type"],
            orientation="h",
            marker_color=zcolors,
            text=top_zrto["ZRTO %"].apply(lambda x: f"{x:.2f}%"),
            textposition="outside",
            textfont_size=9,
        ))
        fig4.add_vline(
            x=1.5, line_dash="dot", line_color="#EA580C",
            annotation_text="Threshold 1.5%",
            annotation_position="top right",
        )
        fig4.update_layout(
            height=480, margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── Scatter ───────────────────────────────────────────────────────────────
    st.markdown("#### 🔍 FAC % vs Overall Conversion % — Bubble = Volume")
    st.caption("Bubble size ∝ volume · Colour = Breach % · Dashed lines = portfolio averages")

    scatter_df = seller_table[seller_table["PHin"] > 500].copy()
    fig5 = px.scatter(
        scatter_df,
        x="FAC %", y="Overall Conversion %",
        size="PHin", color="Breach %",
        text="seller_type",
        color_continuous_scale="RdYlGn_r",
        hover_data={"PHin": ":,", "ZRTO %": ":.2f", "Breach %": ":.1f"},
        size_max=60,
    )
    fig5.update_traces(textposition="top center", textfont_size=9)
    fig5.update_layout(
        height=500, paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
        yaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
        coloraxis_colorbar=dict(title="Breach %"),
    )
    fig5.add_hline(
        y=overall.get("Overall Conversion %", 0), line_dash="dot",
        line_color="#1D4ED8", annotation_text="Avg Conv %",
    )
    fig5.add_vline(
        x=overall.get("FAC %", 0), line_dash="dot",
        line_color="#6D28D9", annotation_text="Avg FAC %",
    )
    st.plotly_chart(fig5, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — DAILY TRENDS
# ═════════════════════════════════════════════════════════════════════════════
else:
    st.markdown(
        f"<div style='font-size:0.82rem;color:#64748B;margin-bottom:12px;'>"
        f"{len(dates)} days · {len(sellers)} sellers · select a metric to explore all panels</div>",
        unsafe_allow_html=True,
    )

    # ── Global metric selector ─────────────────────────────────────────────────
    metric  = st.radio(
        "Active Metric",
        list(METRIC_CONFIG.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )
    cfg     = METRIC_CONFIG[metric]
    thresh  = cfg["thresh"]
    is_risk = cfg["risk"]
    dec     = cfg["decimals"]

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 1 — Daily seller count above / below threshold
    # ─────────────────────────────────────────────────────────────────────────
    direction = "Above" if is_risk else "Below"
    st.markdown(f"#### 📅 Daily Seller Count — {metric} {direction} Threshold ({thresh}%)")
    st.caption("Stacked bars: how many sellers breach vs meet the threshold each day")

    count_rows = []
    for dt in dates:
        day   = daily_df[daily_df["reporting_date"] == dt]
        n_bad  = int((day[metric] > thresh).sum())  if is_risk else int((day[metric] < thresh).sum())
        n_good = int((day[metric] <= thresh).sum()) if is_risk else int((day[metric] >= thresh).sum())
        count_rows.append({
            "date":               fmt_date(dt),
            "Within threshold":   n_good,
            "Outside threshold":  n_bad,
        })

    count_df = pd.DataFrame(count_rows)

    fig_count = go.Figure()
    fig_count.add_bar(
        name="Within threshold (good)",
        x=count_df["date"], y=count_df["Within threshold"],
        marker_color="#16A34A", opacity=0.85,
    )
    fig_count.add_bar(
        name="Outside threshold (bad)",
        x=count_df["date"], y=count_df["Outside threshold"],
        marker_color="#DC2626", opacity=0.85,
    )
    fig_count.update_layout(
        barmode="stack", height=300, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.1),
        xaxis=dict(tickangle=45, gridcolor="#F3F4F6"),
        yaxis=dict(title="# Sellers", gridcolor="#F3F4F6"),
    )
    st.plotly_chart(fig_count, use_container_width=True)

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 2 — Best & Worst rankings
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(f"#### 🏆 Best & Worst Sellers — {metric}")
    st.caption("Overall period · min volume 1,000 PHin")

    rank_agg = daily_df.groupby("seller_type").agg(
        PHin=("PHin", "sum"),
        zero_attempt_num=("zero_attempt_num", "sum"),
        First_attempt_delivered=("First_attempt_delivered", "sum"),
        fac_deno=("fac_deno", "sum"),
        Breach_Num=("Breach_Num", "sum"),
        Breach_Den=("Breach_Den", "sum"),
        conv_num=("conv_num", "sum"),
    ).reset_index()
    rank_agg = rank_agg[rank_agg["PHin"] >= 1000].copy()

    nan = float("nan")
    rank_agg["ZRTO %"]   = (rank_agg["zero_attempt_num"]        / rank_agg["PHin"].replace(0, nan) * 100).round(2)
    rank_agg["FAC %"]    = (rank_agg["First_attempt_delivered"] / rank_agg["fac_deno"].replace(0, nan) * 100).round(2)
    rank_agg["Breach %"] = (rank_agg["Breach_Num"]              / rank_agg["Breach_Den"].replace(0, nan) * 100).round(2)
    rank_agg["Conv %"]   = (rank_agg["conv_num"]                / rank_agg["PHin"].replace(0, nan) * 100).round(2)
    rank_agg = rank_agg.fillna(0)

    sorted_rank   = rank_agg.sort_values(metric, ascending=is_risk)
    best_sellers  = sorted_rank.head(5)
    worst_sellers = sorted_rank.tail(5).iloc[::-1]

    col_best, col_worst = st.columns(2)

    def ranking_bar_chart(data, title, color):
        fig = go.Figure(go.Bar(
            x=data[metric],
            y=data["seller_type"],
            orientation="h",
            marker_color=color,
            text=data[metric].apply(lambda v: f"{v:.{dec}f}%"),
            textposition="outside",
            customdata=data["PHin"],
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"{metric}: %{{x:.{dec}f}}%<br>"
                "Volume: %{customdata:,.0f}<extra></extra>"
            ),
        ))
        fig.update_layout(
            title=dict(text=title, font_size=13),
            height=260, margin=dict(l=0, r=60, t=36, b=0),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(ticksuffix="%", gridcolor="#F3F4F6"),
            yaxis=dict(autorange="reversed"),
        )
        return fig

    with col_best:
        best_label = f"🏆 Best 5 — {'Lowest' if is_risk else 'Highest'} {metric}"
        st.plotly_chart(ranking_bar_chart(best_sellers, best_label, "#15803D"), use_container_width=True)
        for _, row in best_sellers.iterrows():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;"
                f"padding:5px 2px;border-bottom:1px solid #F1F5F9;font-size:0.78rem;'>"
                f"<span style='font-family:monospace;font-weight:600;'>{row['seller_type']}</span>"
                f"<span style='color:#94A3B8;font-size:0.7rem;'>{row['PHin']/1000:.0f}K vol</span>"
                f"<span style='color:#15803D;font-weight:700;font-family:monospace;'>"
                f"{row[metric]:.{dec}f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col_worst:
        worst_label = f"⚠️ Worst 5 — {'Highest' if is_risk else 'Lowest'} {metric}"
        st.plotly_chart(ranking_bar_chart(worst_sellers, worst_label, "#B91C1C"), use_container_width=True)
        for _, row in worst_sellers.iterrows():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;"
                f"padding:5px 2px;border-bottom:1px solid #F1F5F9;font-size:0.78rem;'>"
                f"<span style='font-family:monospace;font-weight:600;'>{row['seller_type']}</span>"
                f"<span style='color:#94A3B8;font-size:0.7rem;'>{row['PHin']/1000:.0f}K vol</span>"
                f"<span style='color:#B91C1C;font-weight:700;font-family:monospace;'>"
                f"{row[metric]:.{dec}f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 3 — Seller trend selector (multi-seller, any metric)
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("#### 📈 Seller Metric Trend — Day-over-Day")
    st.caption("Pick sellers and a metric · delta badges show increment / decrement over the period")

    trend_metrics = list(METRIC_CONFIG.keys()) + ["Volume"]
    tc1, tc2, tc3, tc4 = st.columns([1.4, 1, 1, 1])

    with tc1:
        trend_metric = st.selectbox(
            "Metric", trend_metrics,
            index=trend_metrics.index(metric),
            key="trend_metric_sel",
        )
    with tc2:
        default_s1 = sellers.index("SDL") if "SDL" in sellers else 0
        s1 = st.selectbox("Seller 1", sellers, index=default_s1, key="s1")
    with tc3:
        s2_opts = ["— None —"] + sellers
        default_s2 = s2_opts.index("FCY") if "FCY" in s2_opts else 0
        s2_raw = st.selectbox("Seller 2", s2_opts, index=default_s2, key="s2")
        s2 = None if s2_raw == "— None —" else s2_raw
    with tc4:
        s3_opts = ["— None —"] + sellers
        s3_raw = st.selectbox("Seller 3", s3_opts, index=0, key="s3")
        s3 = None if s3_raw == "— None —" else s3_raw

    selected_s = [s for s in [s1, s2, s3] if s]
    is_pct = trend_metric != "Volume"
    t_dec  = METRIC_CONFIG[trend_metric]["decimals"] if trend_metric in METRIC_CONFIG else 0
    t_risk = METRIC_CONFIG[trend_metric]["risk"]     if trend_metric in METRIC_CONFIG else False

    # Delta badges
    badge_cols = st.columns(len(selected_s))
    for i, seller in enumerate(selected_s):
        sdata  = daily_df[daily_df["seller_type"] == seller].sort_values("reporting_date")
        col_v  = trend_metric if trend_metric in sdata.columns else "PHin"
        y_vals = sdata[col_v].tolist()
        valid  = [v for v in y_vals if v is not None and not np.isnan(float(v))]

        if len(valid) >= 2:
            first, last = valid[0], valid[-1]
            delta = last - first
            is_good = (delta < 0 if t_risk else delta > 0)
            cls   = "delta-up" if is_good else ("delta-down" if delta != 0 else "delta-flat")
            arrow = "↑" if delta > 0.001 else ("↓" if delta < -0.001 else "→")
            sfx   = "%" if is_pct else ""

            with badge_cols[i]:
                st.markdown(
                    f"<div style='background:white;border:1px solid #E4E7EC;"
                    f"border-top:3px solid {PALETTE[i]};border-radius:8px;"
                    f"padding:10px 14px;margin-bottom:10px;'>"
                    f"<div style='font-size:0.68rem;font-weight:600;color:#98A2B3;"
                    f"margin-bottom:4px;text-transform:uppercase;letter-spacing:0.05em;'>{seller}</div>"
                    f"<div style='font-size:1rem;font-weight:700;font-family:monospace;"
                    f"color:{PALETTE[i]};'>"
                    f"{first:.{t_dec}f}{sfx} → {last:.{t_dec}f}{sfx}</div>"
                    f"<div style='margin-top:6px;'>"
                    f"<span class='{cls}'>{arrow} {abs(delta):.{t_dec}f}{sfx}</span>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )

    # Trend line chart
    fig_trend = go.Figure()
    for i, seller in enumerate(selected_s):
        sdata  = daily_df[daily_df["seller_type"] == seller].sort_values("reporting_date")
        col_v  = trend_metric if trend_metric in sdata.columns else "PHin"
        x_vals = [fmt_date(d) for d in sdata["reporting_date"]]
        y_vals = sdata[col_v].tolist()

        fig_trend.add_scatter(
            name=seller,
            x=x_vals, y=y_vals,
            mode="lines+markers",
            line=dict(color=PALETTE[i], width=2.5),
            marker=dict(size=4),
            fill="tozeroy" if len(selected_s) == 1 else "none",
            fillcolor=PALETTE[i] + "15",
        )

    if is_pct and trend_metric in METRIC_CONFIG:
        fig_trend.add_hline(
            y=thresh, line_dash="dot", line_color="#64748B",
            annotation_text=f"Threshold {thresh}%",
            annotation_position="bottom right",
        )

    fig_trend.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.06),
        xaxis=dict(tickangle=45, gridcolor="#F3F4F6"),
        yaxis=dict(
            ticksuffix="%" if is_pct else "",
            gridcolor="#F3F4F6",
            title=trend_metric,
        ),
        hovermode="x unified",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 4 — Daily heatmap (top 20 sellers × dates)
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(f"#### 🔥 Daily Metric Heatmap — {metric}")
    st.caption("Top 20 sellers by volume · every other date · darker = worse performance")

    top20_sellers = seller_table.nlargest(20, "PHin")["seller_type"].tolist()
    show_dates    = dates[::2]

    heat_rows = []
    for s in top20_sellers:
        sdata = daily_df[daily_df["seller_type"] == s].set_index("reporting_date")
        row   = []
        for dt in show_dates:
            val = float(sdata.loc[dt, metric]) if dt in sdata.index else np.nan
            row.append(val)
        heat_rows.append(row)

    heat_array = np.array(heat_rows, dtype=float)
    colorscale = "RdYlGn_r" if is_risk else "RdYlGn"

    text_array = np.where(
        np.isnan(heat_array), "—",
        np.vectorize(lambda v: f"{v:.{dec}f}%")(np.nan_to_num(heat_array)),
    )

    fig_heat = go.Figure(go.Heatmap(
        z=heat_array,
        x=[fmt_date(d) for d in show_dates],
        y=top20_sellers,
        colorscale=colorscale,
        text=text_array,
        texttemplate="%{text}",
        textfont=dict(size=9),
        hoverongaps=False,
        colorbar=dict(title=metric, ticksuffix="%"),
    ))
    fig_heat.update_layout(
        height=max(320, len(top20_sellers) * 26),
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="white",
        xaxis=dict(tickangle=45, side="top"),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;color:#98A2B3;font-size:0.72rem;'>"
    "Seller Performance Dashboard · Data refreshed on load</div>",
    unsafe_allow_html=True,
)
