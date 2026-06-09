"""Housing Insights — interactive glassmorphism dashboard + price prediction model.

Run with:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "Project housing data .csv"

TARGET = "price"
FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement", "yr_built",
]
ALL_COLS = [TARGET] + FEATURES

CONTINUOUS = ["price", "sqft_living", "sqft_lot", "sqft_above", "sqft_basement", "yr_built"]
DISCRETE = ["bedrooms", "bathrooms", "floors", "view", "condition"]

CYAN, VIOLET, AMBER, GREEN, PINK = "#22D3EE", "#8B5CF6", "#F59E0B", "#34D399", "#F472B6"
COLORWAY = [CYAN, VIOLET, AMBER, GREEN, PINK]
GRID = "rgba(148,163,184,0.1)"

ICONS = {
    "dollar": '<line x1="12" y1="2" x2="12" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "home": '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>',
    "ruler": '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.4 2.4 0 0 1 0-3.4l2.6-2.6a2.4 2.4 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/>',
    "area": '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "bars": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "percent": '<line x1="19" y1="5" x2="5" y2="19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
    "scatter": '<circle cx="7.5" cy="7.5" r=".5"/><circle cx="18.5" cy="5.5" r=".5"/><circle cx="11.5" cy="11.5" r=".5"/><circle cx="7.5" cy="16.5" r=".5"/><circle cx="17.5" cy="14.5" r=".5"/><path d="M3 3v18h18"/>',
    "flame": '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "table": '<path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/>',
}


def svg(name: str, size: int = 18) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONS[name]}</svg>'
    )


# ---------------------------------------------------------------------------
# Pure data / model logic (kept Streamlit-free so it can be imported & tested)
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """Clean the raw data and return (clean_df, report) where report is a
    list of (step, detail) strings describing what happened."""
    report = []
    n0 = len(df)

    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[[c for c in ALL_COLS if c in df.columns]]
    df = df.apply(pd.to_numeric, errors="coerce")

    n_nan = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    report.append(("Coerce to numeric & drop missing", f"{n_nan} rows removed"))

    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report.append(("Drop duplicate rows", f"{n_dup} rows removed"))

    bad = (df[TARGET] <= 0) | (df["sqft_living"] <= 0)
    report.append(("Drop invalid rows (price/sqft_living ≤ 0)", f"{int(bad.sum())} rows removed"))
    df = df[~bad]

    for col in ("price", "sqft_lot"):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_cap = int(((df[col] < lo) | (df[col] > hi)).sum())
        df[col] = df[col].clip(lo, hi)
        report.append((f"Cap outliers in `{col}` (IQR rule)", f"{n_cap} values capped at [{lo:,.0f}, {hi:,.0f}]"))

    report.append(("Result", f"{n0:,} rows in → {len(df):,} rows out"))
    return df.reset_index(drop=True), report


def train_model(df: pd.DataFrame) -> dict:
    """Train StandardScaler + LinearRegression on an 80/20 split and return
    the fitted pipeline plus quality metrics and diagnostics."""
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    n, p = len(y_test), len(FEATURES)
    r2 = r2_score(y_test, y_pred)
    cv = cross_val_score(
        Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        X_train, y_train, cv=5, scoring="r2",
    )

    metrics = {
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (n - 1) / (n - p - 1),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_test, y_pred)) * 100,
        "train_r2": float(pipe.score(X_train, y_train)),
        "cv_mean": float(cv.mean()),
        "cv_std": float(cv.std()),
        "n_train": len(y_train),
        "n_test": n,
    }
    coefs = (
        pd.DataFrame({"feature": FEATURES, "coef": pipe["reg"].coef_})
        .sort_values("coef")
        .reset_index(drop=True)
    )
    return {
        "model": pipe,
        "metrics": metrics,
        "y_test": y_test.to_numpy(),
        "y_pred": y_pred,
        "coefs": coefs,
        "feature_ranges": {c: (float(X[c].min()), float(X[c].max())) for c in FEATURES},
    }


def validate_upload(raw: pd.DataFrame):
    """Return (clean_df, missing_columns). Extra columns are dropped."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ALL_COLS if c not in df.columns]
    if missing:
        return None, missing
    return df[ALL_COLS].apply(pd.to_numeric, errors="coerce"), []


# ---------------------------------------------------------------------------
# Formatting / HTML helpers
# ---------------------------------------------------------------------------
def fmt_money(v: float, full: bool = False) -> str:
    if full:
        return f"${v:,.0f}"
    if abs(v) >= 1_000_000:
        return f"${v / 1_000_000:.2f}M"
    if abs(v) >= 1_000:
        return f"${v / 1_000:.0f}K"
    return f"${v:,.0f}"


def kpi_card(label: str, value: str, sub: str, icon: str, accent: str) -> str:
    return f"""
    <div class="kpi-card" style="--accent:{accent}">
        <div class="kpi-icon">{svg(icon)}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>"""


def panel_header(title: str, icon: str) -> str:
    return f'<div class="panel-title">{svg(icon, 16)}{title}</div>'


def section_header(title: str, icon: str) -> str:
    return f'<div class="sidebar-section">{svg(icon, 15)}{title}</div>'


def style_fig(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=10, r=10, t=10, b=10),
        height=height,
        colorway=COLORWAY,
        hoverlabel=dict(bgcolor="#131C33", font_color="#E2E8F0", bordercolor="rgba(255,255,255,0.15)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="rgba(148,163,184,0.2)", linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="rgba(148,163,184,0.2)", linecolor=GRID)
    return fig


# ---------------------------------------------------------------------------
# Cached wrappers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_base_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner="Preprocessing data…")
def cached_preprocess(df: pd.DataFrame):
    return preprocess(df)


@st.cache_data(show_spinner="Training the regression model…")
def cached_train(df: pd.DataFrame) -> dict:
    return train_model(df)


# ---------------------------------------------------------------------------
# Sidebar: data source + filters
# ---------------------------------------------------------------------------
def reset_filters():
    for k in list(st.session_state.keys()):
        if k.startswith("flt_"):
            del st.session_state[k]


def build_sidebar(clean: pd.DataFrame, n_base: int, n_extra: int):
    """Render the sidebar filters and return the filtered dataframe."""
    with st.sidebar:
        st.markdown(section_header("Data source", "database"), unsafe_allow_html=True)
        badge_extra = (
            f'<span class="badge badge-violet">+{n_extra:,} uploaded</span>'
            if n_extra else '<span class="badge badge-violet">no upload</span>'
        )
        st.markdown(
            f'<span class="badge badge-cyan">{n_base:,} base rows</span> {badge_extra}',
            unsafe_allow_html=True,
        )
        st.file_uploader(
            "Upload additional dataset (CSV)",
            type=["csv"],
            key="upload",
            help="Rows with the same 12 columns are appended to the base data. "
                 "Charts, filters and the model all retrain on the combined set.",
        )
        st.divider()

        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.markdown(section_header("Filters", "filter"), unsafe_allow_html=True)
        with c2:
            st.button("Reset", on_click=reset_filters, width="stretch")

        filters = {}
        slider_cfg = {
            "price": ("Price ($)", 1000),
            "sqft_living": ("Living area (sqft)", 10),
            "sqft_above": ("Above-ground area (sqft)", 10),
            "sqft_basement": ("Basement area (sqft)", 10),
            "sqft_lot": ("Lot size (sqft)", 50),
            "yr_built": ("Year built", 1),
        }
        for col, (label, step) in slider_cfg.items():
            lo = int(np.floor(clean[col].min()))
            hi = int(np.ceil(clean[col].max()))
            if lo >= hi:
                continue
            filters[col] = st.slider(label, lo, hi, (lo, hi), step=step, key=f"flt_{col}")

        disc_labels = {
            "bedrooms": "Bedrooms", "bathrooms": "Bathrooms", "floors": "Floors",
            "view": "View score", "condition": "Condition",
        }
        for col in DISCRETE:
            opts = sorted(clean[col].unique().tolist())
            sel = st.multiselect(
                disc_labels[col], opts, default=opts, key=f"flt_{col}",
                help="Empty selection = no filter",
            )
            filters[col] = sel

        wf = st.radio(
            "Waterfront", ["All", "Yes", "No"], horizontal=True, key="flt_waterfront"
        )

    mask = pd.Series(True, index=clean.index)
    for col in slider_cfg:
        if col in filters:
            lo, hi = filters[col]
            mask &= clean[col].between(lo, hi)
    for col in DISCRETE:
        if filters[col]:
            mask &= clean[col].isin(filters[col])
    if wf == "Yes":
        mask &= clean["waterfront"] == 1
    elif wf == "No":
        mask &= clean["waterfront"] == 0

    filtered = clean[mask]
    with st.sidebar:
        st.markdown(
            f'<span class="badge badge-amber">{svg("home", 13)} '
            f'{len(filtered):,} of {len(clean):,} properties match</span>',
            unsafe_allow_html=True,
        )
    return filtered


# ---------------------------------------------------------------------------
# Tab 1 — Overview
# ---------------------------------------------------------------------------
def render_overview(d: pd.DataFrame, full: pd.DataFrame):
    if d.empty:
        st.markdown(
            f'<div class="empty-state">{panel_header("No properties match the current filters", "filter")}'
            "Loosen or reset the filters in the sidebar to see the data.</div>",
            unsafe_allow_html=True,
        )
        return

    med, med_all = d["price"].median(), full["price"].median()
    delta = (med - med_all) / med_all * 100
    arrow = ("delta-up", "▲") if delta >= 0 else ("delta-down", "▼")
    ppsf = (d["price"] / d["sqft_living"]).mean()

    st.markdown("#### Key Metrics")
    cols = st.columns(4, gap="medium")
    cards = [
        ("Median price", fmt_money(med), f'<span class="{arrow[0]}">{arrow[1]} {abs(delta):.1f}%</span> vs full dataset', "dollar", CYAN),
        ("Properties", f"{len(d):,}", f"{len(d) / len(full) * 100:.0f}% of dataset selected", "home", VIOLET),
        ("Avg price / sqft", f"${ppsf:,.0f}", "living-area dollars per square foot", "ruler", AMBER),
        ("Avg living area", f"{d['sqft_living'].mean():,.0f} sqft", f"median {d['sqft_living'].median():,.0f} sqft", "area", GREEN),
    ]
    for col, args in zip(cols, cards):
        col.markdown(kpi_card(*args), unsafe_allow_html=True)

    st.write("")
    n_wf = int((d["waterfront"] == 1).sum())
    cols_b = st.columns(4, gap="medium")
    cards_b = [
        ("Average price", fmt_money(d["price"].mean()), f"std deviation {fmt_money(d['price'].std())}", "dollar", VIOLET),
        ("Price range", f"{fmt_money(d['price'].min())} – {fmt_money(d['price'].max())}", "lowest to highest in selection", "activity", CYAN),
        ("Avg rooms", f"{d['bedrooms'].mean():.1f} bd · {d['bathrooms'].mean():.1f} ba", f"average floors {d['floors'].mean():.1f}", "home", GREEN),
        ("Avg year built", f"{d['yr_built'].mean():.0f}", f"waterfront homes: {n_wf} ({n_wf / len(d) * 100:.1f}%)", "area", AMBER),
    ]
    for col, args in zip(cols_b, cards_b):
        col.markdown(kpi_card(*args), unsafe_allow_html=True)

    st.write("")
    money_axis = dict(tickprefix="$", tickformat="~s")

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1, st.container(key="glass_ov_hist"):
        st.markdown(panel_header("Price distribution", "bars"), unsafe_allow_html=True)
        fig = px.histogram(d, x="price", nbins=36, color_discrete_sequence=[CYAN])
        fig.update_traces(marker_line_width=0, opacity=0.9,
                          hovertemplate="Price %{x}<br>%{y} properties<extra></extra>")
        fig.add_vline(x=med, line_dash="dash", line_color=AMBER, line_width=2,
                      annotation_text=f"  median {fmt_money(med)}",
                      annotation_font=dict(color=AMBER, size=12))
        fig.add_vline(x=d["price"].mean(), line_dash="dot", line_color=VIOLET, line_width=2,
                      annotation_text=f"  mean {fmt_money(d['price'].mean())}",
                      annotation_position="bottom right",
                      annotation_font=dict(color="#C4B5FD", size=12))
        fig.update_layout(bargap=0.12, xaxis_title=None, yaxis_title="Properties",
                          xaxis=money_axis)
        st.plotly_chart(style_fig(fig), width="stretch")

    with r1c2, st.container(key="glass_ov_scatter"):
        st.markdown(panel_header("Living area vs price", "scatter"), unsafe_allow_html=True)
        fig = px.scatter(
            d, x="sqft_living", y="price", color="condition",
            color_continuous_scale=[CYAN, VIOLET, AMBER], opacity=0.45,
        )
        fig.update_traces(marker=dict(size=6, line=dict(width=0)))
        if len(d) >= 2:
            k, b = np.polyfit(d["sqft_living"], d["price"], 1)
            xs = np.array([d["sqft_living"].min(), d["sqft_living"].max()])
            fig.add_trace(go.Scatter(
                x=xs, y=k * xs + b, mode="lines", name="trend",
                line=dict(color=AMBER, dash="dash", width=2.5),
            ))
        fig.update_layout(xaxis_title="Living area (sqft)", yaxis_title=None,
                          yaxis=money_axis, showlegend=False,
                          coloraxis_colorbar=dict(title="Condition", thickness=12, len=0.8))
        st.plotly_chart(style_fig(fig), width="stretch")

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1, st.container(key="glass_ov_beds"):
        st.markdown(panel_header("Average price by bedrooms", "home"), unsafe_allow_html=True)
        g = d.groupby("bedrooms", as_index=False)["price"].mean()
        fig = px.bar(g, x="bedrooms", y="price", color="price",
                     color_continuous_scale=[CYAN, VIOLET],
                     text=[fmt_money(v) for v in g["price"]])
        fig.update_traces(marker_line_width=0, textposition="outside",
                          textfont=dict(family="Space Grotesk", size=11, color="#CBD5E1"),
                          hovertemplate="%{x} bedrooms<br>avg %{y:$,.0f}<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Bedrooms",
                          yaxis_title=None, yaxis=dict(**money_axis), xaxis=dict(dtick=1),
                          bargap=0.25)
        fig.update_yaxes(range=[0, g["price"].max() * 1.18])
        st.plotly_chart(style_fig(fig), width="stretch")

    with r2c2, st.container(key="glass_ov_decade"):
        st.markdown(panel_header("Median price by build decade", "activity"), unsafe_allow_html=True)
        g = (d.assign(decade=(d["yr_built"] // 10) * 10)
               .groupby("decade", as_index=False)["price"].median())
        fig = go.Figure(go.Scatter(
            x=g["decade"], y=g["price"], mode="lines+markers",
            line=dict(color=CYAN, width=3, shape="spline", smoothing=0.8),
            marker=dict(size=8, color=VIOLET, line=dict(color=CYAN, width=1.5)),
            fill="tozeroy", fillcolor="rgba(34,211,238,0.1)",
            hovertemplate="%{x}s<br>median %{y:$,.0f}<extra></extra>",
        ))
        fig.update_layout(xaxis_title="Decade built", yaxis_title=None,
                          yaxis=money_axis, xaxis=dict(dtick=10))
        st.plotly_chart(style_fig(fig), width="stretch")

    r3c1, r3c2 = st.columns([1.25, 1], gap="medium")
    with r3c1, st.container(key="glass_ov_corr"):
        st.markdown(panel_header("Feature correlation matrix", "table"), unsafe_allow_html=True)
        st.caption("Warm = positive correlation · cold = negative. Hover for exact values.")
        corr = d[ALL_COLS].corr()
        fig = px.imshow(corr, zmin=-1, zmax=1, aspect="auto",
                        color_continuous_scale="RdBu_r")
        fig.update_traces(hovertemplate="%{x} × %{y}<br>correlation %{z:.2f}<extra></extra>")
        fig.update_layout(coloraxis_colorbar=dict(title="r", thickness=12, len=0.85),
                          xaxis=dict(tickangle=-35))
        st.plotly_chart(style_fig(fig, height=430), width="stretch")

    with r3c2, st.container(key="glass_ov_donut"):
        st.markdown(panel_header("Properties by condition", "target"), unsafe_allow_html=True)
        st.caption("Share of homes in each condition grade (1 = worst, 5 = best).")
        g = d["condition"].value_counts().sort_index()
        pulls = [0.06 if v == g.max() else 0 for v in g.values]
        fig = go.Figure(go.Pie(
            labels=[f"Condition {c}" for c in g.index], values=g.values, hole=0.62,
            sort=False, pull=pulls,
            marker=dict(colors=COLORWAY, line=dict(color="#0F172A", width=3)),
            textinfo="percent", textfont=dict(family="Space Grotesk", size=12),
            hovertemplate="%{label}<br>%{value:,} properties (%{percent})<extra></extra>",
        ))
        fig.update_layout(annotations=[dict(
            text=f"<b>{len(d):,}</b><br>homes", showarrow=False,
            font=dict(family="Space Grotesk", size=17, color="#E2E8F0"),
        )])
        st.plotly_chart(style_fig(fig, height=430), width="stretch")


# ---------------------------------------------------------------------------
# Tab 2 — Explorer
# ---------------------------------------------------------------------------
def render_explorer(d: pd.DataFrame):
    if d.empty:
        st.markdown(
            f'<div class="empty-state">{panel_header("Nothing to explore", "filter")}'
            "No rows match the current filters.</div>",
            unsafe_allow_html=True,
        )
        return

    c1, c2, c3 = st.columns([1.3, 1.1, 2], gap="medium")
    with c1:
        sort_col = st.selectbox("Sort by", ALL_COLS, index=0)
    with c2:
        order = st.radio("Order", ["Descending", "Ascending"], horizontal=True)
    with c3:
        st.write("")
        st.download_button(
            f"{len(d):,} rows — download filtered CSV",
            d.to_csv(index=False).encode(),
            file_name="housing_filtered.csv",
            mime="text/csv",
        )

    table = d.sort_values(sort_col, ascending=(order == "Ascending"))
    st.dataframe(
        table,
        width="stretch",
        height=560,
        hide_index=True,
        column_config={
            "price": st.column_config.ProgressColumn(
                "price ($)", format="dollar",
                min_value=0, max_value=float(d["price"].max()),
            ),
            "sqft_living": st.column_config.NumberColumn("sqft_living", format="%d"),
            "sqft_lot": st.column_config.NumberColumn("sqft_lot", format="%d"),
            "yr_built": st.column_config.NumberColumn("yr_built", format="%d"),
        },
    )
    st.caption("Tip: clicking any column header also sorts the table interactively.")


# ---------------------------------------------------------------------------
# Tab 3 — Model Lab
# ---------------------------------------------------------------------------
def render_model_lab(art: dict, report: list, n_rows: int):
    m = art["metrics"]

    st.markdown(
        f'<span class="badge badge-cyan">Linear Regression</span> '
        f'<span class="badge badge-violet">{m["n_train"]:,} training rows (80%)</span> '
        f'<span class="badge badge-amber">{m["n_test"]:,} test rows (20%)</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Trained on the full preprocessed dataset ({n_rows:,} rows) with a "
        "StandardScaler + LinearRegression pipeline. Sidebar filters do not affect the model."
    )

    cols = st.columns(4, gap="medium")
    cards = [
        ("R² score", f"{m['r2']:.3f}", f"{m['r2'] * 100:.1f}% of price variation explained", "target", CYAN),
        ("RMSE", fmt_money(m["rmse"]), "typical prediction error", "activity", VIOLET),
        ("MAE", fmt_money(m["mae"]), "average absolute error", "bars", AMBER),
        ("MAPE", f"{m['mape']:.1f}%", "average % deviation from true price", "percent", GREEN),
    ]
    for col, args in zip(cols, cards):
        col.markdown(kpi_card(*args), unsafe_allow_html=True)

    st.write("")
    cols2 = st.columns(4, gap="medium")
    fit_gap = m["train_r2"] - m["r2"]
    cards2 = [
        ("Adjusted R²", f"{m['adj_r2']:.3f}", "penalised for the 11 features used", "target", PINK),
        ("Cross-validation R²", f"{m['cv_mean']:.3f} ± {m['cv_std']:.3f}", "5-fold CV on the training set", "table", CYAN),
        ("Train R²", f"{m['train_r2']:.3f}", f"gap vs test: {fit_gap:+.3f} (no overfitting)" if abs(fit_gap) < 0.05 else f"gap vs test: {fit_gap:+.3f}", "flame", VIOLET),
        ("Split", "80 / 20", "train / test, random_state = 42", "area", AMBER),
    ]
    for col, args in zip(cols2, cards2):
        col.markdown(kpi_card(*args), unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="glass_ml_avp"):
        st.markdown(panel_header("Actual vs predicted (test set)", "scatter"), unsafe_allow_html=True)
        lims = [min(art["y_test"].min(), art["y_pred"].min()),
                max(art["y_test"].max(), art["y_pred"].max())]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=art["y_test"], y=art["y_pred"], mode="markers", name="properties",
            marker=dict(color=CYAN, size=6, opacity=0.5),
        ))
        fig.add_trace(go.Scatter(
            x=lims, y=lims, mode="lines", name="perfect fit",
            line=dict(color=AMBER, dash="dash", width=2),
        ))
        fig.update_layout(xaxis_title="Actual price ($)", yaxis_title="Predicted price ($)")
        st.plotly_chart(style_fig(fig, height=360), width="stretch")

    with c2, st.container(key="glass_ml_res"):
        st.markdown(panel_header("Residuals vs predicted", "activity"), unsafe_allow_html=True)
        resid = art["y_test"] - art["y_pred"]
        fig = go.Figure(go.Scatter(
            x=art["y_pred"], y=resid, mode="markers",
            marker=dict(color=VIOLET, size=6, opacity=0.5),
        ))
        fig.add_hline(y=0, line_dash="dash", line_color=AMBER)
        fig.update_layout(xaxis_title="Predicted price ($)", yaxis_title="Residual ($)")
        st.plotly_chart(style_fig(fig, height=360), width="stretch")

    with st.container(key="glass_ml_coef"):
        st.markdown(panel_header("Feature influence (standardized coefficients)", "bars"), unsafe_allow_html=True)
        st.caption("Price change ($) for a one-standard-deviation increase in each feature, all else equal.")
        coefs = art["coefs"]
        fig = go.Figure(go.Bar(
            x=coefs["coef"], y=coefs["feature"], orientation="h",
            marker=dict(color=[GREEN if v >= 0 else "#F87171" for v in coefs["coef"]]),
        ))
        fig.update_layout(xaxis_title="Coefficient ($ per std. dev.)", yaxis_title=None)
        st.plotly_chart(style_fig(fig, height=380), width="stretch")

    with st.expander("Preprocessing report — what happened before training"):
        for step, detail in report:
            st.markdown(f"- **{step}** — {detail}")


# ---------------------------------------------------------------------------
# Tab 4 — Predict
# ---------------------------------------------------------------------------
def render_predict(art: dict, clean: pd.DataFrame):
    m, model = art["metrics"], art["model"]
    med = clean.median()

    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(key="glass_pr_form"):
        st.markdown(panel_header("Describe the property", "home"), unsafe_allow_html=True)
        with st.form("predict_form", border=False):
            st.markdown("**Size**")
            s1, s2 = st.columns(2)
            sqft_living = s1.number_input("Living area (sqft)", 200, 15000, int(med["sqft_living"]), step=50)
            sqft_lot = s2.number_input("Lot size (sqft)", 500, 500000, int(med["sqft_lot"]), step=100)
            s3, s4 = st.columns(2)
            sqft_above = s3.number_input("Above-ground (sqft)", 200, 12000, int(med["sqft_above"]), step=50)
            sqft_basement = s4.number_input("Basement (sqft)", 0, 5000, int(med["sqft_basement"]), step=50)

            st.markdown("**Rooms**")
            r1, r2, r3 = st.columns(3)
            bedrooms = r1.slider("Bedrooms", 1, 10, int(med["bedrooms"]))
            bathrooms = r2.slider("Bathrooms", 1, 8, int(med["bathrooms"]))
            floors = r3.slider("Floors", 1, 4, int(med["floors"]))

            st.markdown("**Quality & age**")
            q1, q2 = st.columns(2)
            condition = q1.select_slider("Condition (1 = worst, 5 = best)", [1, 2, 3, 4, 5], int(med["condition"]))
            view = q2.select_slider("View score (0–4)", [0, 1, 2, 3, 4], int(med["view"]))
            q3, q4 = st.columns(2)
            yr_built = q3.slider("Year built", 1900, 2026, int(med["yr_built"]))
            waterfront = q4.toggle("Waterfront property")

            submitted = st.form_submit_button("Predict price", width="stretch")

    with right:
        if submitted:
            row = pd.DataFrame([{
                "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
                "sqft_lot": sqft_lot, "floors": floors, "waterfront": int(waterfront),
                "view": view, "condition": condition, "sqft_above": sqft_above,
                "sqft_basement": sqft_basement, "yr_built": yr_built,
            }])[FEATURES]
            pred = max(0.0, float(model.predict(row)[0]))
            lo, hi = max(0.0, pred - m["rmse"]), pred + m["rmse"]
            pct = float((clean["price"] < pred).mean() * 100)

            st.markdown(f"""
            <div class="predict-card">
              <div class="predict-card-inner">
                <div class="predict-eyebrow">{svg("sparkles", 14)} Estimated property value</div>
                <div class="predict-value">{fmt_money(pred, full=True)}</div>
                <div class="predict-range">Expected range: <strong>{fmt_money(lo)} – {fmt_money(hi)}</strong>
                    <br>(prediction ± test RMSE)</div>
                <div class="pct-track"><div class="pct-fill" style="width:{pct:.0f}%"></div></div>
                <div class="pct-caption">More expensive than {pct:.0f}% of properties in the dataset</div>
              </div>
            </div>""", unsafe_allow_html=True)

            out_of_range = [
                f for f, (flo, fhi) in art["feature_ranges"].items()
                if not (flo <= float(row.iloc[0][f]) <= fhi)
            ]
            if out_of_range:
                st.warning(
                    "These inputs are outside the range the model was trained on, "
                    f"so the estimate is an extrapolation: **{', '.join(out_of_range)}**"
                )
            st.write("")
            k1, k2 = st.columns(2)
            k1.markdown(kpi_card("Model R²", f"{m['r2']:.3f}", "quality of this model", "target", CYAN), unsafe_allow_html=True)
            k2.markdown(kpi_card("Typical error", fmt_money(m["rmse"]), "test-set RMSE", "activity", VIOLET), unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="empty-state">{panel_header("Awaiting your inputs", "sparkles")}'
                "Fill in the property details and press <b>Predict price</b> "
                "to get an instant valuation from the regression model.</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Housing Insights",
        page_icon=":material/home:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{(APP_DIR / 'style.css').read_text()}</style>", unsafe_allow_html=True)

    # ---- data source (base + optional appended upload) ----
    base = load_base_data()
    n_extra, upload_err = 0, None
    combined = base
    upload = st.session_state.get("upload")
    if upload is not None:
        try:
            extra, missing = validate_upload(pd.read_csv(upload))
        except Exception as e:  # malformed CSV
            extra, missing = None, []
            upload_err = f"Could not read the file: {e}"
        if missing:
            upload_err = "Upload ignored — missing required columns: " + ", ".join(f"`{c}`" for c in missing)
        elif extra is not None:
            combined = pd.concat([base, extra], ignore_index=True)
            n_extra = len(extra)
            sig = (upload.name, upload.size)
            if st.session_state.get("upload_sig") != sig:
                st.session_state["upload_sig"] = sig
                st.toast(f"Appended {n_extra:,} rows from {upload.name}", icon="✅")

    clean, report = cached_preprocess(combined)
    art = cached_train(clean)

    # ---- hero ----
    h1, h2 = st.columns([3, 1.2])
    with h1:
        st.markdown(
            '<div class="hero-title">Housing Insights</div>'
            '<div class="hero-sub">Interactive market explorer & linear-regression price engine</div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f'<div style="text-align:right;padding-top:0.9rem">'
            f'<span class="badge badge-cyan">{len(clean):,} properties</span> '
            f'<span class="badge badge-amber">R² {art["metrics"]["r2"]:.2f}</span></div>',
            unsafe_allow_html=True,
        )

    filtered = build_sidebar(clean, len(base), n_extra)
    if upload_err:
        st.error(upload_err)

    tab_ov, tab_ex, tab_ml, tab_pr = st.tabs(
        ["Overview", "Explorer", "Model Lab", "Predict"]
    )
    with tab_ov:
        render_overview(filtered, clean)
    with tab_ex:
        render_explorer(filtered)
    with tab_ml:
        render_model_lab(art, report, len(clean))
    with tab_pr:
        render_predict(art, clean)


if __name__ == "__main__":
    main()
