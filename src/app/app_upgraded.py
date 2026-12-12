from collections import Counter
from pathlib import Path
import html
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartInsight AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "final_logistic_regression_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "final_tfidf_vectorizer.pkl"

LOGO_CANDIDATES = [
    BASE_DIR / "assets" / "logo.png.png",
    BASE_DIR / "assets" / "logo.png"
]

LOGO_PATH = next(
    (path for path in LOGO_CANDIDATES if path.exists()),
    None
)

# =========================================================
# CONSTANTS
# =========================================================

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

# ---------------------------------------------------------
# THEME: change every colour of the app from this one block
# ---------------------------------------------------------

# Text colour for everything written next to charts and on the page:
# chart titles, axis labels, legends, captions, KPI cards, labels
TEXT_COLOR = "#ffffff"

# Sentiment colours (used in all charts, cards and badges)
SENTIMENT_COLORS = {
    "Positive": "#22c55e",   # green
    "Neutral": "#facc15",    # yellow
    "Negative": "#ef4444"    # red
}

# Accent colours
ACCENT_BLUE = "#38bdf8"
ACCENT_PURPLE = "#a78bfa"
ACCENT_PINK = "#f472b6"

# Info / warning / success / error message boxes
# (e.g. "Upload a CSV file in Bulk Analysis ...")
ALERT_TEXT_COLOR = "#ffffff"   # black text
ALERT_BG = "#000000"           # light blue box (so black text is readable)
ALERT_BORDER = "#38bdf8"

# Page background (3-colour gradient) and card backgrounds
BG_1, BG_2, BG_3 = "#050b18", "#0a1428", "#080d1c"
CARD_1, CARD_2 = "rgba(18,38,68,.95)", "rgba(23,28,61,.95)"

# Colour scales of the heatmap-style charts
# (any Plotly name: Viridis, Plasma, Blues, Greens, Reds, Oranges, Cividis ...)
SCALE_TOPIC_BAR = "Sunset"
SCALE_TREEMAP = "Purples"
SCALE_HEATMAP = "Inferno"
SCALE_WORDS = "Teal"
SCALE_BUBBLE = "RdYlGn"

# Colours of the model-comparison radar chart (one per phone model)
RADAR_PALETTE = px.colors.qualitative.Bold

SENTIMENT_EMOJI = {
    "Positive": "🟢",
    "Neutral": "🟡",
    "Negative": "🔴"
}


# =========================================================
# CUSTOM CSS
# =========================================================

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Font is applied to text elements only, so Streamlit icons keep working */
html, body, .stApp, .stMarkdown, p, label, button, input, textarea,
h1, h2, h3, h4, h5, h6, li, td, th {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(0,119,255,.16), transparent 35%),
        radial-gradient(circle at 88% 78%, rgba(153,51,255,.15), transparent 35%),
        linear-gradient(135deg,__BG1__,__BG2__,__BG3__);
    color: __TEXT__;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.6rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background: rgba(7,17,35,.97);
    border-right: 1px solid rgba(96,165,250,.2);
}

section[data-testid="stSidebar"] * {
    color: __TEXT__;
}

h1,h2,h3 {
    color: __TEXT__ !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(15,30,53,.6);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(96,165,250,.18);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 16px;
    color: __TEXT__;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg,rgba(8,124,240,.35),rgba(124,58,237,.35));
    color: __TEXT__ !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

.stTextArea textarea,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #0b1728 !important;
    color: __TEXT__ !important;
    border-color: #334e70 !important;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg,#087cf0,#7c3aed);
    color: __BTN__ !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: .65rem 1.2rem;
    transition: all .2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    box-shadow: 0 6px 22px rgba(59,130,246,.4);
    transform: translateY(-1px);
}

/* KPI cards */
.metric-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg,__CARD1__,__CARD2__);
    border: 1px solid rgba(96,165,250,.28);
    border-radius: 16px;
    padding: 18px 18px 16px 18px;
    min-height: 118px;
    transition: transform .2s ease, box-shadow .2s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 28px rgba(0,0,0,.35);
}

.metric-card::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 5px;
    background: var(--accent, #38bdf8);
}

.metric-label {
    color: __TEXT__;
    font-size: 12px;
    letter-spacing: .8px;
    text-transform: uppercase;
    font-weight: 600;
}

.metric-value {
    color: __TEXT__;
    font-size: 30px;
    font-weight: 800;
    margin-top: 6px;
}

.metric-sub {
    color: __TEXT__;
    font-size: 12px;
    margin-top: 2px;
}

.section-card {
    background: rgba(15,30,53,.85);
    border: 1px solid rgba(96,165,250,.2);
    border-radius: 14px;
    padding: 18px;
}

.insight-card {
    background: linear-gradient(135deg,rgba(14,35,66,.9),rgba(30,25,70,.9));
    border: 1px solid rgba(167,139,250,.28);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 10px;
    color: __TEXT__;
    font-size: 14.5px;
}

.topic-chip {
    display: inline-block;
    padding: 4px 12px;
    margin: 3px 6px 3px 0;
    border-radius: 999px;
    background: rgba(56,189,248,.14);
    border: 1px solid rgba(56,189,248,.4);
    color: __TEXT__;
    font-size: 13px;
    font-weight: 600;
}

.small-note {
    color: __TEXT__;
    font-size: 13px;
}

/* ---- Pure white text everywhere around the charts ---- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] *,
[data-testid="stFileUploader"] label,
[data-testid="stCheckbox"] label *,
.stSlider label, .stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"],
.stSlider [data-testid="stThumbValue"],
.stMultiSelect label, .stSelectbox label {
    color: __TEXT__ !important;
}

/* ---- Message boxes (st.info / st.warning / st.success / st.error) ---- */
[data-testid="stAlert"],
[data-testid="stAlertContainer"] {
    background: __ALERT_BG__ !important;
    border: 1px solid __ALERT_BORDER__ !important;
    border-radius: 12px;
}

[data-testid="stAlert"] *,
[data-testid="stAlertContainer"] * {
    color: __ALERT_TEXT__ !important;
}

.stTabs [data-baseweb="tab"] p {
    color: __TEXT__ !important;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
"""

for _token, _value in {
    "__TEXT__": TEXT_COLOR,
    "__BTN__": "#ffffff",
    "__ALERT_TEXT__": ALERT_TEXT_COLOR,
    "__ALERT_BG__": ALERT_BG,
    "__ALERT_BORDER__": ALERT_BORDER,
    "__BG1__": BG_1,
    "__BG2__": BG_2,
    "__BG3__": BG_3,
    "__CARD1__": CARD_1,
    "__CARD2__": CARD_2,
}.items():
    _CSS = _CSS.replace(_token, _value)

st.markdown(_CSS, unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Vectorizer not found: {VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def clean_text(text):

    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_reviews(reviews, model, vectorizer):

    cleaned_reviews = [
        clean_text(review) for review in reviews
    ]

    transformed = vectorizer.transform(cleaned_reviews)

    predictions = model.predict(transformed)

    probabilities = model.predict_proba(transformed)

    classes = [str(label) for label in model.classes_]

    result = pd.DataFrame({
        "Predicted Sentiment": predictions
    })

    result["Confidence"] = probabilities.max(axis=1) * 100

    for index, sentiment in enumerate(classes):
        result[f"{sentiment} Probability (%)"] = (
            probabilities[:, index] * 100
        )

    return result


# =========================================================
# MODEL EXPLAINABILITY
# =========================================================

def explain_prediction(review, model, vectorizer, predicted_label, top_n=8):
    """Words that pushed the model towards its predicted class."""

    if not hasattr(model, "coef_"):
        return None

    classes = [str(c) for c in model.classes_]

    if predicted_label not in classes:
        return None

    class_index = classes.index(predicted_label)
    coef = model.coef_

    if coef.shape[0] == 1:
        weights = coef[0] if class_index == 1 else -coef[0]
    else:
        weights = coef[class_index]

    x = vectorizer.transform([clean_text(review)]).tocoo()

    if x.nnz == 0:
        return None

    names = vectorizer.get_feature_names_out()

    rows = [
        (names[col], float(value * weights[col]))
        for col, value in zip(x.col, x.data)
    ]

    frame = pd.DataFrame(rows, columns=["Word", "Impact"])

    top_for = frame.nlargest(top_n, "Impact")
    top_against = frame.nsmallest(top_n, "Impact")

    combined = pd.concat([top_for, top_against]).drop_duplicates("Word")

    return combined.sort_values("Impact")


@st.cache_data(show_spinner=False)
def top_terms_per_class(_model, _vectorizer, n=12):
    """Strongest words per sentiment class from the model weights."""

    if not hasattr(_model, "coef_"):
        return None

    classes = [str(c) for c in _model.classes_]
    names = _vectorizer.get_feature_names_out()
    coef = _model.coef_

    if coef.shape[0] != len(classes):
        return None

    rows = []

    for index, label in enumerate(classes):
        top_idx = np.argsort(coef[index])[::-1][:n]

        for position in top_idx:
            rows.append({
                "Sentiment": label,
                "Word": names[position],
                "Weight": float(coef[index][position])
            })

    return pd.DataFrame(rows)


# =========================================================
# COMPLAINT TOPIC DETECTION
# =========================================================

TOPIC_KEYWORDS = {
    "Battery": [
        "battery", "charging", "charge", "drain",
        "backup", "power"
    ],
    "Camera": [
        "camera", "photo", "picture", "selfie",
        "video", "lens"
    ],
    "Display": [
        "display", "screen", "brightness", "touch",
        "resolution", "pixels"
    ],
    "Performance": [
        "slow", "lag", "freeze", "hang",
        "performance", "processor", "speed"
    ],
    "Heating": [
        "heating", "overheat", "hot", "temperature"
    ],
    "Price": [
        "price", "expensive", "cost", "value",
        "money", "cheap"
    ],
    "Software": [
        "software", "update", "android", "bug",
        "application", "app"
    ],
    "Build Quality": [
        "quality", "damage", "broken", "plastic",
        "durability", "build"
    ]
}

UNCLASSIFIED = "Other / Unclassified"


def detect_topics(review):

    text = clean_text(review)
    found = []

    for topic, keywords in TOPIC_KEYWORDS.items():

        if any(
            re.search(r"\b" + re.escape(word) + r"\b", text)
            for word in keywords
        ):
            found.append(topic)

    return found if found else [UNCLASSIFIED]


def topic_rows(data, review_col):
    """One row per (review, topic)."""

    frame = data.copy()
    frame["Detected Topics"] = frame[review_col].apply(detect_topics)

    return frame.explode("Detected Topics")


# =========================================================
# CHART HELPERS
# =========================================================

def style_fig(fig, height=380, legend_below=True):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
        margin=dict(l=10, r=10, t=55, b=10),
        height=height,
        title=dict(font=dict(size=17, color=TEXT_COLOR)),
        legend=dict(font=dict(color=TEXT_COLOR)),
        hoverlabel=dict(
            bgcolor="#0f1e35",
            font=dict(size=13, color=TEXT_COLOR)
        )
    )

    if legend_below:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.12,
                xanchor="center",
                x=0.5,
                font=dict(color=TEXT_COLOR)
            )
        )

    # Axis ticks, axis titles and grid
    axis_style = dict(
        gridcolor="rgba(255,255,255,.12)",
        zeroline=False,
        tickfont=dict(color=TEXT_COLOR),
        title_font=dict(color=TEXT_COLOR),
        linecolor="rgba(255,255,255,.35)"
    )

    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)

    # Radar charts
    fig.update_polars(
        radialaxis=dict(
            tickfont=dict(color=TEXT_COLOR),
            gridcolor="rgba(255,255,255,.2)"
        ),
        angularaxis=dict(
            tickfont=dict(color=TEXT_COLOR, size=13),
            gridcolor="rgba(255,255,255,.2)"
        )
    )

    # Colour bars (heatmap, bubble chart)
    fig.update_coloraxes(
        colorbar=dict(
            tickfont=dict(color=TEXT_COLOR),
            title_font=dict(color=TEXT_COLOR)
        )
    )

    # Text printed on bars, slices and treemap tiles
    fig.update_traces(
        textfont=dict(color=TEXT_COLOR),
        selector=dict(type="bar")
    )
    fig.update_traces(
        textfont=dict(color=TEXT_COLOR, size=15),
        selector=dict(type="pie")
    )
    fig.update_traces(
        textfont=dict(color=TEXT_COLOR, size=14),
        selector=dict(type="treemap")
    )

    return fig


def show(fig, key):
    st.plotly_chart(fig, use_container_width=True, key=key)


def donut_chart(counts, title="Sentiment Distribution"):

    labels = [s for s in SENTIMENT_ORDER if s in counts.index]
    values = [int(counts[s]) for s in labels]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.62,
        marker=dict(
            colors=[SENTIMENT_COLORS[s] for s in labels],
            line=dict(color="#0a1428", width=3)
        ),
        textinfo="percent",
        textfont=dict(size=15),
        hovertemplate="%{label}: %{value:,} reviews<extra></extra>",
        sort=False
    ))

    fig.update_layout(
        annotations=[dict(
            text=f"<b>{sum(values):,}</b><br>reviews",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color=TEXT_COLOR)
        )]
    )

    fig.update_layout(title=title)

    return style_fig(fig, height=360)


def gauge_chart(value, title, vmin, vmax, steps, bar_color, suffix=""):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(suffix=suffix, font=dict(size=36, color=TEXT_COLOR)),
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR)),
        gauge=dict(
            axis=dict(
                range=[vmin, vmax],
                tickcolor=TEXT_COLOR,
                tickfont=dict(color=TEXT_COLOR)
            ),
            bar=dict(color=bar_color, thickness=0.28),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=steps
        )
    ))

    return style_fig(fig, height=270, legend_below=False)


def net_sentiment_gauge(net):

    steps = [
        dict(range=[-100, -20], color="rgba(239,68,68,.30)"),
        dict(range=[-20, 20], color="rgba(250,204,21,.25)"),
        dict(range=[20, 100], color="rgba(34,197,94,.30)")
    ]

    color = "#22c55e" if net > 20 else "#ef4444" if net < -20 else "#facc15"

    return gauge_chart(
        net, "Net Sentiment Score", -100, 100, steps, color
    )


def confidence_gauge(value, title="Model Confidence"):

    steps = [
        dict(range=[0, 50], color="rgba(239,68,68,.25)"),
        dict(range=[50, 75], color="rgba(250,204,21,.22)"),
        dict(range=[75, 100], color="rgba(34,197,94,.28)")
    ]

    return gauge_chart(
        value, title, 0, 100, steps, ACCENT_BLUE, suffix="%"
    )


def density_curve(values, bins=60, smooth=3, value_range=(0, 100)):
    """Smoothed density curve (histogram + gaussian kernel)."""

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 2:
        return None, None

    hist, edges = np.histogram(
        values, bins=bins, range=value_range, density=True
    )

    centers = (edges[:-1] + edges[1:]) / 2

    half = 3 * smooth
    kernel_x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (kernel_x / smooth) ** 2)
    kernel /= kernel.sum()

    padded = np.pad(hist, half, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")

    return centers, smoothed


def confidence_curves(df, title="Model Confidence Curves by Sentiment"):

    fig = go.Figure()

    for sentiment in SENTIMENT_ORDER:

        subset = df.loc[
            df["Predicted Sentiment"].astype(str) == sentiment,
            "Confidence"
        ]

        x, y = density_curve(subset.values, value_range=(30, 100))

        if x is None:
            continue

        color = SENTIMENT_COLORS[sentiment]

        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode="lines",
            name=sentiment,
            line=dict(color=color, width=3, shape="spline"),
            fill="tozeroy",
            hovertemplate=(
                f"{sentiment}<br>Confidence %{{x:.0f}}%"
                "<extra></extra>"
            )
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Model confidence (%)",
        yaxis_title="Density"
    )

    for trace in fig.data:
        base = SENTIMENT_COLORS[trace.name].lstrip("#")
        r, g, b = (int(base[i:i + 2], 16) for i in (0, 2, 4))
        trace.fillcolor = f"rgba({r},{g},{b},0.18)"

    return style_fig(fig, height=360)


def cumulative_sentiment_curve(df):
    """Running share of each sentiment as more reviews are processed."""

    labels = df["Predicted Sentiment"].astype(str).reset_index(drop=True)

    n = len(labels)

    if n < 20:
        return None

    step = max(1, n // 400)
    positions = np.arange(step, n + 1, step)

    fig = go.Figure()

    for sentiment in SENTIMENT_ORDER:

        running = (labels == sentiment).cumsum().values

        fig.add_trace(go.Scatter(
            x=positions,
            y=running[positions - 1] / positions * 100,
            mode="lines",
            name=sentiment,
            line=dict(
                color=SENTIMENT_COLORS[sentiment],
                width=3,
                shape="spline"
            )
        ))

    fig.update_layout(
        title="Cumulative Sentiment Share (stability curve)",
        xaxis_title="Reviews processed",
        yaxis_title="Share (%)"
    )

    return style_fig(fig, height=360)


def build_trend(df, date_col):

    frame = df.copy()
    frame["_date"] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=["_date"])
    frame["Predicted Sentiment"] = frame["Predicted Sentiment"].astype(str)

    if len(frame) < 10:
        return None

    span_days = (frame["_date"].max() - frame["_date"].min()).days

    if span_days <= 60:
        freq, label = "D", "daily"
    elif span_days <= 540:
        freq, label = "W", "weekly"
    else:
        freq, label = "MS", "monthly"

    grouped = (
        frame.set_index("_date")
        .groupby([pd.Grouper(freq=freq), "Predicted Sentiment"])
        .size()
        .unstack(fill_value=0)
    )

    grouped.columns.name = None

    for sentiment in SENTIMENT_ORDER:
        if sentiment not in grouped.columns:
            grouped[sentiment] = 0

    grouped["Total"] = grouped[SENTIMENT_ORDER].sum(axis=1)
    grouped = grouped[grouped["Total"] > 0]

    for sentiment in SENTIMENT_ORDER:
        grouped[f"{sentiment} %"] = (
            grouped[sentiment] / grouped["Total"] * 100
        )

    grouped["Net Sentiment"] = (
        grouped["Positive %"] - grouped["Negative %"]
    )

    for column in ["Positive %", "Neutral %", "Negative %", "Net Sentiment"]:
        grouped[column] = (
            grouped[column].rolling(3, min_periods=1, center=True).mean()
        )

    return grouped, label


def trend_chart(grouped, label):

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=grouped.index,
            y=grouped["Total"],
            name="Review volume",
            marker_color="rgba(148,163,184,.22)",
            hovertemplate="%{y} reviews<extra></extra>"
        ),
        secondary_y=False
    )

    for sentiment in ["Positive", "Negative"]:

        fig.add_trace(
            go.Scatter(
                x=grouped.index,
                y=grouped[f"{sentiment} %"],
                name=f"{sentiment} %",
                mode="lines+markers",
                line=dict(
                    color=SENTIMENT_COLORS[sentiment],
                    width=3,
                    shape="spline"
                ),
                marker=dict(size=5)
            ),
            secondary_y=True
        )

    fig.add_trace(
        go.Scatter(
            x=grouped.index,
            y=grouped["Net Sentiment"],
            name="Net sentiment",
            mode="lines",
            line=dict(color=ACCENT_PURPLE, width=2, dash="dot", shape="spline")
        ),
        secondary_y=True
    )

    fig.update_layout(title=f"Sentiment Trend Over Time ({label}, smoothed)")
    fig.update_yaxes(title_text="Reviews", secondary_y=False)
    fig.update_yaxes(title_text="Share / score", secondary_y=True)

    return style_fig(fig, height=420)


# =========================================================
# DATA HELPERS
# =========================================================

def sentiment_counts(data):

    counts = data["Predicted Sentiment"].astype(str).value_counts()

    return counts.reindex(SENTIMENT_ORDER, fill_value=0)


def net_sentiment(counts, total):

    if total == 0:
        return 0.0

    return (counts["Positive"] - counts["Negative"]) / total * 100


def product_table(df, product_col, min_reviews=1):

    data = df.dropna(subset=[product_col]).copy()
    data[product_col] = data[product_col].astype(str).str.strip()
    data = data[data[product_col].ne("")]
    data["Predicted Sentiment"] = data["Predicted Sentiment"].astype(str)

    if data.empty:
        return pd.DataFrame()

    grouped = (
        data.groupby([product_col, "Predicted Sentiment"])
        .size()
        .unstack(fill_value=0)
    )

    grouped.columns.name = None

    for sentiment in SENTIMENT_ORDER:
        if sentiment not in grouped.columns:
            grouped[sentiment] = 0

    grouped["Total Reviews"] = grouped[SENTIMENT_ORDER].sum(axis=1)
    grouped = grouped[grouped["Total Reviews"] >= min_reviews]

    for sentiment in SENTIMENT_ORDER:
        grouped[f"{sentiment} %"] = (
            grouped[sentiment] / grouped["Total Reviews"] * 100
        )

    grouped["Net Sentiment"] = (
        grouped["Positive %"] - grouped["Negative %"]
    )

    grouped["Avg Confidence"] = (
        data.groupby(product_col)["Confidence"].mean()
        .reindex(grouped.index)
    )

    return grouped


def generate_insights(df, product_col, review_col):

    insights = []

    total = len(df)
    counts = sentiment_counts(df)

    pos = counts["Positive"] / total * 100
    neg = counts["Negative"] / total * 100
    net = pos - neg

    if net >= 50:
        mood = "strongly favourable"
    elif net >= 20:
        mood = "generally favourable"
    elif net > -20:
        mood = "mixed"
    else:
        mood = "largely unfavourable"

    insights.append((
        "📈",
        f"Overall customer mood is <b>{mood}</b>: {pos:.1f}% positive "
        f"vs {neg:.1f}% negative (net score {net:+.1f})."
    ))

    average_conf = df["Confidence"].mean()
    low_conf = (df["Confidence"] < 60).mean() * 100

    insights.append((
        "🎯",
        f"Average model confidence is <b>{average_conf:.1f}%</b>; "
        f"{low_conf:.1f}% of predictions are below 60% and worth a "
        "manual check."
    ))

    if review_col and review_col in df.columns:

        negatives = df[df["Predicted Sentiment"].astype(str) == "Negative"]

        if not negatives.empty:

            topics = topic_rows(negatives, review_col)
            topics = topics[topics["Detected Topics"] != UNCLASSIFIED]

            if not topics.empty:

                top_topic = topics["Detected Topics"].value_counts()
                name = top_topic.index[0]
                share = top_topic.iloc[0] / len(negatives) * 100

                insights.append((
                    "🔧",
                    f"<b>{html.escape(str(name))}</b> is the most mentioned "
                    f"topic in negative reviews ({share:.1f}% of them)."
                ))

    if product_col and product_col in df.columns:

        table = product_table(df, product_col, min_reviews=5)

        if len(table) >= 2:

            best = table["Net Sentiment"].idxmax()
            worst = table["Net Sentiment"].idxmin()

            insights.append((
                "🏆",
                f"Best received model: <b>{html.escape(str(best))}</b> "
                f"(net {table.loc[best, 'Net Sentiment']:+.1f}). "
                f"Weakest: <b>{html.escape(str(worst))}</b> "
                f"(net {table.loc[worst, 'Net Sentiment']:+.1f}). "
                "Products with at least 5 reviews only."
            ))

    return insights


# =========================================================
# REUSABLE DISPLAY FUNCTIONS
# =========================================================

def metric_card(label, value, sub="", accent="#38bdf8"):

    st.markdown(
        f"""
        <div class="metric-card" style="--accent:{accent};">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    if LOGO_PATH:
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown("# 📱")

    st.markdown("---")

    st.markdown("## SmartInsight AI")

    st.caption("Smartphone Customer Intelligence Platform")

    st.markdown("---")

    st.markdown("### 🤖 Machine Learning Model")

    st.markdown("""
    **Algorithm:** Logistic Regression

    **Feature Extraction:** TF-IDF

    **Test Accuracy:** 84.91%

    **Macro F1-score:** 0.7082
    """)

    st.markdown("---")

    st.markdown("### Sentiment Classes")

    st.markdown("🟢 Positive")
    st.markdown("🟡 Neutral")
    st.markdown("🔴 Negative")

    st.markdown("---")

    current = st.session_state.get("analysis_df")

    if current is not None and not current.empty:

        st.markdown("### 📂 Current Session")
        st.write(f"**{len(current):,}** reviews analyzed")

        if st.button("🗑️ Clear analysis", use_container_width=True):

            for key in [
                "analysis_df", "review_column",
                "product_column", "date_column"
            ]:
                st.session_state.pop(key, None)

            st.rerun()

        st.markdown("---")

    st.caption("Powered by Machine Learning and NLP")


# =========================================================
# HEADER
# =========================================================

header1, header2 = st.columns([1, 5])

with header1:

    if LOGO_PATH:
        st.image(str(LOGO_PATH), width=125)
    else:
        st.markdown("# 📱")

with header2:

    st.markdown("""
    <h1 style="
        font-size:40px;
        font-weight:800;
        margin-bottom:3px;
        background:linear-gradient(90deg,#38BDF8,#a78bfa);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;">
        SmartInsight AI
    </h1>
    <p style="color:__TEXT__;font-size:16px;">
        Smartphone Customer Intelligence Platform
    </p>
    """.replace("__TEXT__", TEXT_COLOR), unsafe_allow_html=True)

st.markdown("---")


# =========================================================
# LOAD MODEL
# =========================================================

try:
    model, vectorizer = load_model()
    model_loaded = True

except Exception as error:
    model_loaded = False
    st.error("Unable to load the trained model.")
    st.code(str(error))


if model_loaded:

    tabs = st.tabs([
        "📊 Executive Dashboard",
        "📁 Bulk Analysis",
        "📱 Smartphone Comparison",
        "🔎 Complaint Intelligence",
        "✍️ Review Analyzer",
        "🤖 ML Performance"
    ])

    # =====================================================
    # TAB 1: EXECUTIVE DASHBOARD
    # =====================================================

    with tabs[0]:

        st.subheader("Executive Intelligence Dashboard")

        analysis = st.session_state.get("analysis_df")
        review_col = st.session_state.get("review_column")
        product_col = st.session_state.get("product_column")
        date_col = st.session_state.get("date_column")

        if analysis is None or analysis.empty:

            st.info(
                "Upload a CSV file in Bulk Analysis to generate "
                "your real customer intelligence dashboard."
            )

            st.markdown("### What this platform provides")

            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("#### 📈 Sentiment Trends")
                st.write(
                    "Track positive, negative and neutral opinions "
                    "with smoothed trend curves over time."
                )

            with c2:
                st.markdown("#### 📱 Product Insights")
                st.write(
                    "Compare smartphone models with radar charts, "
                    "bubble charts and rankings."
                )

            with c3:
                st.markdown("#### 🔍 Customer Complaints")
                st.write(
                    "Spot frequently mentioned issues with topic "
                    "heatmaps and word frequency charts."
                )

        else:

            counts = sentiment_counts(analysis)
            total = len(analysis)
            net = net_sentiment(counts, total)

            positive = int(counts["Positive"])
            negative = int(counts["Negative"])
            neutral = int(counts["Neutral"])

            c1, c2, c3, c4, c5 = st.columns(5)

            with c1:
                metric_card(
                    "Reviews Analyzed", f"{total:,}",
                    "in this session", ACCENT_BLUE
                )

            with c2:
                metric_card(
                    "Positive", f"{positive / total * 100:.1f}%",
                    f"{positive:,} reviews", SENTIMENT_COLORS["Positive"]
                )

            with c3:
                metric_card(
                    "Neutral", f"{neutral / total * 100:.1f}%",
                    f"{neutral:,} reviews", SENTIMENT_COLORS["Neutral"]
                )

            with c4:
                metric_card(
                    "Negative", f"{negative / total * 100:.1f}%",
                    f"{negative:,} reviews", SENTIMENT_COLORS["Negative"]
                )

            with c5:
                metric_card(
                    "Net Sentiment", f"{net:+.1f}",
                    "positive % − negative %", ACCENT_PURPLE
                )

            st.markdown("")

            left, middle, right = st.columns([1.2, 1, 1])

            with left:
                show(donut_chart(counts), "dash_donut")

            with middle:
                show(net_sentiment_gauge(net), "dash_net_gauge")
                show(
                    confidence_gauge(
                        analysis["Confidence"].mean(),
                        "Average Model Confidence"
                    ),
                    "dash_conf_gauge"
                )

            with right:

                fig = go.Figure(go.Bar(
                    x=[int(counts[s]) for s in SENTIMENT_ORDER],
                    y=SENTIMENT_ORDER,
                    orientation="h",
                    marker_color=[
                        SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER
                    ],
                    text=[
                        f"{counts[s] / total * 100:.1f}%"
                        for s in SENTIMENT_ORDER
                    ],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:,}<extra></extra>"
                ))

                fig.update_layout(title="Review Volume by Sentiment")
                fig.update_yaxes(autorange="reversed")

                show(style_fig(fig, height=360, legend_below=False), "dash_bars")

            curve_left, curve_right = st.columns(2)

            with curve_left:
                show(confidence_curves(analysis), "dash_conf_curves")

            with curve_right:

                trend = None

                if date_col and date_col in analysis.columns:
                    trend = build_trend(analysis, date_col)

                if trend is not None:
                    show(trend_chart(*trend), "dash_trend")
                else:
                    stability = cumulative_sentiment_curve(analysis)

                    if stability is not None:
                        show(stability, "dash_stability")
                        st.caption(
                            "Select a date column in Bulk Analysis to "
                            "see a sentiment trend over time instead."
                        )

            st.markdown("### 💡 Automatic Insights")

            for icon, text in generate_insights(
                analysis, product_col, review_col
            ):
                st.markdown(
                    f'<div class="insight-card">{icon}&nbsp; {text}</div>',
                    unsafe_allow_html=True
                )

            st.caption(
                "Dashboard figures are calculated from the "
                "reviews analyzed in this session."
            )

    # =====================================================
    # TAB 2: BULK REVIEW ANALYSIS
    # =====================================================

    with tabs[1]:

        st.subheader("Bulk Customer Review Analysis")

        st.write(
            "Upload a CSV file containing smartphone customer reviews. "
            "The trained model will classify every valid review."
        )

        uploaded_file = st.file_uploader(
            "Upload your reviews CSV file",
            type=["csv"],
            key="bulk_csv"
        )

        if uploaded_file is not None:

            try:

                uploaded_data = pd.read_csv(uploaded_file)

                if uploaded_data.empty:
                    st.warning("The uploaded CSV file is empty.")

                else:

                    st.success(
                        f"File loaded successfully: "
                        f"{len(uploaded_data):,} rows"
                    )

                    st.markdown("### Preview")

                    st.dataframe(
                        uploaded_data.head(5),
                        use_container_width=True
                    )

                    columns = uploaded_data.columns.tolist()

                    s1, s2, s3 = st.columns(3)

                    with s1:
                        review_col_choice = st.selectbox(
                            "Review text column",
                            columns
                        )

                    with s2:
                        product_col_choice = st.selectbox(
                            "Product/model column (optional)",
                            ["Not available"] + columns
                        )

                    with s3:
                        date_col_choice = st.selectbox(
                            "Date column (optional)",
                            ["Not available"] + columns
                        )

                    st.caption(
                        "A product column enables smartphone comparison. "
                        "A date column enables sentiment trend curves."
                    )

                    if st.button(
                        "🚀 Analyze All Reviews",
                        use_container_width=True,
                        key="bulk_analyze"
                    ):

                        valid_mask = (
                            uploaded_data[review_col_choice].notna()
                            & uploaded_data[review_col_choice]
                            .astype(str).str.strip().ne("")
                        )

                        valid_data = uploaded_data.loc[valid_mask].copy()

                        if valid_data.empty:

                            st.warning("No valid review text was found.")

                        else:

                            with st.spinner(
                                f"Analyzing {len(valid_data):,} reviews..."
                            ):

                                predictions = predict_reviews(
                                    valid_data[review_col_choice].tolist(),
                                    model,
                                    vectorizer
                                )

                                results_new = valid_data.reset_index(
                                    drop=True
                                ).copy()

                                predictions = predictions.reset_index(
                                    drop=True
                                )

                                results_new = pd.concat(
                                    [results_new, predictions],
                                    axis=1
                                )

                                st.session_state["analysis_df"] = results_new
                                st.session_state["review_column"] = (
                                    review_col_choice
                                )
                                st.session_state["product_column"] = (
                                    product_col_choice
                                    if product_col_choice != "Not available"
                                    else None
                                )
                                st.session_state["date_column"] = (
                                    date_col_choice
                                    if date_col_choice != "Not available"
                                    else None
                                )

                            st.success(
                                f"Successfully analyzed "
                                f"{len(results_new):,} reviews!"
                            )

                            st.rerun()

            except Exception as error:

                st.error("Unable to read or analyze this CSV file.")
                st.code(str(error))

        results = st.session_state.get("analysis_df")

        if results is not None and not results.empty:

            st.markdown("---")

            st.markdown("### Analysis Results")

            counts = sentiment_counts(results)
            total = len(results)

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric("Total Reviews", f"{total:,}")

            with c2:
                st.metric("Positive", f"{counts['Positive']:,}")

            with c3:
                st.metric("Negative", f"{counts['Negative']:,}")

            with c4:
                st.metric("Neutral", f"{counts['Neutral']:,}")

            g1, g2 = st.columns(2)

            with g1:
                show(donut_chart(counts), "bulk_donut")

            with g2:
                show(confidence_curves(results), "bulk_curves")

            st.markdown("### Predicted Review Data")

            filter_sentiment = st.selectbox(
                "Filter reviews by sentiment",
                ["All"] + SENTIMENT_ORDER,
                key="result_filter"
            )

            if filter_sentiment == "All":
                display_data = results
            else:
                display_data = results[
                    results["Predicted Sentiment"].astype(str)
                    == filter_sentiment
                ]

            st.dataframe(
                display_data,
                use_container_width=True,
                height=350
            )

            csv_data = results.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "⬇️ Download Complete Analysis CSV",
                data=csv_data,
                file_name="smartinsight_review_analysis.csv",
                mime="text/csv",
                use_container_width=True
            )

    # =====================================================
    # TAB 3: SMARTPHONE COMPARISON
    # =====================================================

    with tabs[2]:

        st.subheader("Smartphone Product Comparison")

        analysis = st.session_state.get("analysis_df")
        product_col = st.session_state.get("product_column")

        if analysis is None or analysis.empty:

            st.info("First upload and analyze a CSV file in Bulk Analysis.")

        elif not product_col or product_col not in analysis.columns:

            st.warning(
                "Your uploaded CSV does not have a selected product "
                "column. Upload a file containing smartphone model "
                "names to use this feature."
            )

        else:

            min_reviews = st.slider(
                "Minimum reviews required per smartphone",
                min_value=1,
                max_value=50,
                value=5
            )

            grouped = product_table(analysis, product_col, min_reviews)

            if grouped.empty:

                st.warning(
                    "No smartphone models meet the selected "
                    "minimum review requirement."
                )

            else:

                ranked = grouped.sort_values(
                    "Net Sentiment", ascending=False
                )

                selected_products = st.multiselect(
                    "Select smartphone models",
                    options=ranked.index.tolist(),
                    default=ranked.index.tolist()[:6]
                )

                if not selected_products:

                    st.info("Select at least one smartphone model.")

                else:

                    selected = ranked.loc[selected_products]

                    k1, k2, k3 = st.columns(3)

                    best = selected["Net Sentiment"].idxmax()
                    worst = selected["Net Sentiment"].idxmin()
                    busiest = selected["Total Reviews"].idxmax()

                    with k1:
                        metric_card(
                            "Best Net Sentiment",
                            html.escape(str(best)),
                            f"net {selected.loc[best, 'Net Sentiment']:+.1f}",
                            SENTIMENT_COLORS["Positive"]
                        )

                    with k2:
                        metric_card(
                            "Weakest Net Sentiment",
                            html.escape(str(worst)),
                            f"net {selected.loc[worst, 'Net Sentiment']:+.1f}",
                            SENTIMENT_COLORS["Negative"]
                        )

                    with k3:
                        metric_card(
                            "Most Reviewed",
                            html.escape(str(busiest)),
                            f"{int(selected.loc[busiest, 'Total Reviews']):,} reviews",
                            ACCENT_BLUE
                        )

                    st.markdown("")

                    plot_data = selected.reset_index().rename(
                        columns={selected.index.name or "index": "Model"}
                    )

                    if "Model" not in plot_data.columns:
                        plot_data = plot_data.rename(
                            columns={plot_data.columns[0]: "Model"}
                        )

                    plot_data = plot_data.sort_values(
                        "Net Sentiment", ascending=True
                    )

                    p1, p2 = st.columns(2)

                    with p1:

                        fig = go.Figure()

                        for sentiment in SENTIMENT_ORDER:
                            fig.add_trace(go.Bar(
                                y=plot_data["Model"],
                                x=plot_data[f"{sentiment} %"],
                                name=sentiment,
                                orientation="h",
                                marker_color=SENTIMENT_COLORS[sentiment],
                                hovertemplate=(
                                    f"{sentiment}: %{{x:.1f}}%<extra></extra>"
                                )
                            ))

                        fig.update_layout(
                            barmode="stack",
                            title="Sentiment Mix per Model (ranked by net score)",
                            xaxis_title="Share of reviews (%)"
                        )

                        show(style_fig(fig, height=430), "cmp_stacked")

                    with p2:

                        fig = px.scatter(
                            plot_data,
                            x="Total Reviews",
                            y="Positive %",
                            size="Total Reviews",
                            color="Net Sentiment",
                            hover_name="Model",
                            color_continuous_scale=SCALE_BUBBLE,
                            size_max=48,
                            title="Popularity vs Satisfaction (bubble size = reviews)"
                        )

                        fig.update_layout(
                            coloraxis_colorbar=dict(title="Net")
                        )

                        show(style_fig(fig, height=430, legend_below=False), "cmp_bubble")

                    if len(selected) >= 2:

                        radar_metrics = [
                            "Positive %", "Neutral %", "Negative %",
                            "Avg Confidence", "Volume Index"
                        ]

                        radar_data = selected.copy()
                        radar_data["Volume Index"] = (
                            radar_data["Total Reviews"]
                            / radar_data["Total Reviews"].max() * 100
                        )

                        radar = go.Figure()

                        palette = RADAR_PALETTE

                        for number, (model_name, row) in enumerate(
                            radar_data.head(6).iterrows()
                        ):

                            values = [row[m] for m in radar_metrics]

                            radar.add_trace(go.Scatterpolar(
                                r=values + values[:1],
                                theta=radar_metrics + radar_metrics[:1],
                                name=str(model_name),
                                fill="toself",
                                opacity=0.55,
                                line=dict(color=palette[number % len(palette)])
                            ))

                        radar.update_layout(
                            title="Product Profile Radar (top 6 selected)",
                            polar=dict(
                                bgcolor="rgba(0,0,0,0)",
                                radialaxis=dict(
                                    range=[0, 100],
                                    gridcolor="rgba(148,163,184,.2)"
                                ),
                                angularaxis=dict(
                                    gridcolor="rgba(148,163,184,.2)"
                                )
                            )
                        )

                        show(style_fig(radar, height=460), "cmp_radar")

                    st.markdown("### Comparison Table")

                    table = selected.sort_values(
                        "Net Sentiment", ascending=False
                    )[[
                        "Total Reviews", "Positive %", "Neutral %",
                        "Negative %", "Net Sentiment", "Avg Confidence"
                    ]].round(2)

                    st.dataframe(
                        table,
                        use_container_width=True,
                        column_config={
                            "Positive %": st.column_config.ProgressColumn(
                                "Positive %", min_value=0, max_value=100,
                                format="%.1f"
                            ),
                            "Neutral %": st.column_config.ProgressColumn(
                                "Neutral %", min_value=0, max_value=100,
                                format="%.1f"
                            ),
                            "Negative %": st.column_config.ProgressColumn(
                                "Negative %", min_value=0, max_value=100,
                                format="%.1f"
                            )
                        }
                    )

                    st.caption(
                        "Percentages are based on model predictions "
                        "for the uploaded reviews, not verified "
                        "customer satisfaction scores."
                    )

    # =====================================================
    # TAB 4: COMPLAINT INTELLIGENCE
    # =====================================================

    with tabs[3]:

        st.subheader("Customer Complaint Intelligence")

        analysis = st.session_state.get("analysis_df")
        review_col = st.session_state.get("review_column")
        product_col = st.session_state.get("product_column")

        if analysis is None or analysis.empty:

            st.info(
                "Upload and analyze reviews first to discover "
                "frequently mentioned customer issues."
            )

        elif not review_col or review_col not in analysis.columns:

            st.warning("Review text column is unavailable.")

        else:

            negative_only = st.checkbox(
                "Analyze negative reviews only",
                value=True
            )

            topic_data = analysis.copy()
            topic_data["Predicted Sentiment"] = (
                topic_data["Predicted Sentiment"].astype(str)
            )

            if negative_only:
                topic_data = topic_data[
                    topic_data["Predicted Sentiment"] == "Negative"
                ]

            if topic_data.empty:

                st.info("No reviews available for this topic analysis.")

            else:

                topic_data["Detected Topics"] = (
                    topic_data[review_col].apply(detect_topics)
                )

                exploded = topic_data.explode("Detected Topics")

                topic_counts = (
                    exploded["Detected Topics"]
                    .value_counts()
                    .rename_axis("Topic")
                    .reset_index(name="Review Mentions")
                )

                topic_counts["Share of Reviews (%)"] = (
                    topic_counts["Review Mentions"] / len(topic_data) * 100
                ).round(1)

                t1, t2 = st.columns(2)

                with t1:

                    bar = px.bar(
                        topic_counts.sort_values("Review Mentions"),
                        x="Review Mentions",
                        y="Topic",
                        orientation="h",
                        color="Review Mentions",
                        color_continuous_scale=SCALE_TOPIC_BAR,
                        title="Frequently Mentioned Topics"
                    )

                    bar.update_layout(coloraxis_showscale=False)

                    show(style_fig(bar, height=400, legend_below=False), "cmp_topic_bar")

                with t2:

                    tree = px.treemap(
                        topic_counts,
                        path=["Topic"],
                        values="Review Mentions",
                        color="Review Mentions",
                        color_continuous_scale=SCALE_TREEMAP,
                        title="Topic Share (treemap)"
                    )

                    tree.update_layout(coloraxis_showscale=False)

                    show(style_fig(tree, height=400, legend_below=False), "cmp_topic_tree")

                # --- Topic x sentiment (always on all reviews) ---

                all_topics = topic_rows(
                    analysis.assign(
                        **{"Predicted Sentiment": analysis[
                            "Predicted Sentiment"
                        ].astype(str)}
                    ),
                    review_col
                )

                topic_sentiment = (
                    all_topics.groupby(["Detected Topics", "Predicted Sentiment"])
                    .size()
                    .reset_index(name="Reviews")
                )

                stacked = px.bar(
                    topic_sentiment,
                    x="Detected Topics",
                    y="Reviews",
                    color="Predicted Sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={
                        "Predicted Sentiment": SENTIMENT_ORDER
                    },
                    barmode="stack",
                    title="Sentiment Split per Topic (all reviews)"
                )

                stacked.update_layout(xaxis_title="Topic")

                show(style_fig(stacked, height=380), "cmp_topic_stack")

                # --- Product x topic heatmap ---

                if product_col and product_col in topic_data.columns:

                    heat_source = exploded.dropna(subset=[product_col]).copy()
                    heat_source[product_col] = heat_source[product_col].astype(str)

                    top_products = (
                        heat_source[product_col].value_counts().head(10).index
                    )

                    heat_source = heat_source[
                        heat_source[product_col].isin(top_products)
                    ]

                    if not heat_source.empty:

                        pivot = pd.crosstab(
                            heat_source[product_col],
                            heat_source["Detected Topics"]
                        )

                        heat = px.imshow(
                            pivot,
                            color_continuous_scale=SCALE_HEATMAP,
                            aspect="auto",
                            text_auto=True,
                            title="Complaint Heatmap: Model × Topic (top 10 models)"
                        )

                        show(
                            style_fig(heat, height=440, legend_below=False),
                            "cmp_heat"
                        )

                # --- Word frequency ---

                tokens = Counter()

                for text in topic_data[review_col].astype(str):
                    for word in re.findall(r"[a-z]{3,}", clean_text(text)):
                        if word not in ENGLISH_STOP_WORDS:
                            tokens[word] += 1

                if tokens:

                    words = pd.DataFrame(
                        tokens.most_common(20),
                        columns=["Word", "Count"]
                    ).sort_values("Count")

                    word_fig = px.bar(
                        words,
                        x="Count",
                        y="Word",
                        orientation="h",
                        color="Count",
                        color_continuous_scale=SCALE_WORDS,
                        title="Top 20 Words in the Selected Reviews"
                    )

                    word_fig.update_layout(coloraxis_showscale=False)

                    show(
                        style_fig(word_fig, height=520, legend_below=False),
                        "cmp_words"
                    )

                st.markdown("### Explore Customer Feedback")

                selected_topic = st.selectbox(
                    "Select a topic",
                    topic_counts["Topic"].tolist()
                )

                selected_reviews = topic_data[
                    topic_data["Detected Topics"].apply(
                        lambda topics: selected_topic in topics
                    )
                ]

                st.write(
                    f"Reviews mentioning {selected_topic}: "
                    f"{len(selected_reviews):,}"
                )

                st.dataframe(
                    selected_reviews[
                        [review_col, "Predicted Sentiment"]
                    ].head(100),
                    use_container_width=True
                )

                st.caption(
                    "Topic detection uses keyword matching. "
                    "It identifies mentions, not confirmed root causes "
                    "or the severity of a product defect. A review may "
                    "belong to multiple topics."
                )

    # =====================================================
    # TAB 5: INDIVIDUAL REVIEW ANALYZER
    # =====================================================

    with tabs[4]:

        st.subheader("Individual Review Analyzer")

        st.write(
            "Analyze one newly received smartphone review "
            "without uploading a CSV file."
        )

        review = st.text_area(
            "Enter customer review",
            height=180,
            placeholder=(
                "Example: The camera is excellent, but "
                "the battery drains very quickly..."
            ),
            key="single_review"
        )

        st.caption("This model is trained on English-language reviews.")

        if st.button(
            "🔍 Analyze Individual Review",
            use_container_width=True
        ):

            if not review.strip():

                st.warning("Please enter a review first.")

            else:

                try:

                    with st.spinner("Analyzing review..."):

                        prediction_data = predict_reviews(
                            [review], model, vectorizer
                        )

                    prediction = str(
                        prediction_data.iloc[0]["Predicted Sentiment"]
                    )

                    confidence = float(
                        prediction_data.iloc[0]["Confidence"]
                    )

                    color = SENTIMENT_COLORS.get(prediction, ACCENT_BLUE)
                    emoji = SENTIMENT_EMOJI.get(prediction, "📊")

                    r1, r2 = st.columns([1, 1])

                    with r1:

                        st.markdown(
                            f"""
                            <div class="section-card"
                                 style="text-align:center;padding:34px;
                                        border-color:{color};">
                                <div style="color:{TEXT_COLOR};letter-spacing:1px;">
                                    PREDICTED SENTIMENT
                                </div>
                                <div style="font-size:40px;font-weight:800;
                                            color:{color};margin:14px;">
                                    {emoji} {html.escape(prediction)}
                                </div>
                                <div style="color:{TEXT_COLOR};">
                                    Model confidence: {confidence:.2f}%
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        topics = detect_topics(review)

                        chips = "".join(
                            f'<span class="topic-chip">{html.escape(t)}</span>'
                            for t in topics
                        )

                        st.markdown(
                            f"**Detected topics**<br>{chips}",
                            unsafe_allow_html=True
                        )

                    with r2:
                        show(confidence_gauge(confidence), "single_gauge")

                    probability_columns = [
                        column for column in prediction_data.columns
                        if column.endswith("Probability (%)")
                    ]

                    prob_frame = pd.DataFrame({
                        "Sentiment": [
                            c.replace(" Probability (%)", "")
                            for c in probability_columns
                        ],
                        "Probability": [
                            float(prediction_data.iloc[0][c])
                            for c in probability_columns
                        ]
                    })

                    e1, e2 = st.columns(2)

                    with e1:

                        prob_fig = px.bar(
                            prob_frame,
                            x="Probability",
                            y="Sentiment",
                            orientation="h",
                            color="Sentiment",
                            color_discrete_map=SENTIMENT_COLORS,
                            text=prob_frame["Probability"].map("{:.1f}%".format),
                            title="Class Probabilities"
                        )

                        prob_fig.update_layout(showlegend=False)
                        prob_fig.update_xaxes(range=[0, 100])
                        prob_fig.update_traces(textposition="outside")

                        show(
                            style_fig(prob_fig, height=330, legend_below=False),
                            "single_probs"
                        )

                    with e2:

                        impact = explain_prediction(
                            review, model, vectorizer, prediction
                        )

                        if impact is not None and not impact.empty:

                            impact_fig = go.Figure(go.Bar(
                                x=impact["Impact"],
                                y=impact["Word"],
                                orientation="h",
                                marker_color=[
                                    SENTIMENT_COLORS["Positive"] if v >= 0 else SENTIMENT_COLORS["Negative"]
                                    for v in impact["Impact"]
                                ],
                                hovertemplate="%{y}: %{x:.3f}<extra></extra>"
                            ))

                            impact_fig.update_layout(
                                title=f"Why “{prediction}”? Word influence"
                            )

                            show(
                                style_fig(
                                    impact_fig, height=330,
                                    legend_below=False
                                ),
                                "single_impact"
                            )

                            st.caption(
                                "Green words pushed the model towards the "
                                "predicted class; red words pushed against it."
                            )

                        else:
                            st.info(
                                "No known vocabulary words were found "
                                "in this review."
                            )

                    with st.expander("View submitted review"):
                        st.write(review)

                except Exception as error:

                    st.error("Prediction failed.")
                    st.code(str(error))

    # =====================================================
    # TAB 6: MACHINE LEARNING PERFORMANCE
    # =====================================================

    with tabs[5]:

        st.subheader("Machine Learning Model Performance")

        st.write(
            "Performance of the final Logistic Regression model "
            "on the independent test dataset."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("Test Accuracy", "84.91%", "independent test set",
                        SENTIMENT_COLORS["Positive"])

        with c2:
            metric_card("Macro F1-score", "0.7082", "average over 3 classes",
                        SENTIMENT_COLORS["Neutral"])

        with c3:
            metric_card("Test Reviews", "4,785", "never seen in training",
                        ACCENT_BLUE)

        st.markdown("")

        report = pd.DataFrame({
            "Sentiment": ["Negative", "Neutral", "Positive"],
            "Precision": [0.83, 0.39, 0.91],
            "Recall": [0.78, 0.40, 0.94],
            "F1-score": [0.81, 0.39, 0.93],
            "Support": [1271, 406, 3108]
        })

        m1, m2 = st.columns(2)

        with m1:

            long_report = report.melt(
                id_vars=["Sentiment", "Support"],
                value_vars=["Precision", "Recall", "F1-score"],
                var_name="Metric",
                value_name="Score"
            )

            grouped_fig = px.bar(
                long_report,
                x="Sentiment",
                y="Score",
                color="Metric",
                barmode="group",
                text=long_report["Score"].map("{:.2f}".format),
                color_discrete_sequence=[ACCENT_BLUE, ACCENT_PURPLE, ACCENT_PINK],
                title="Precision, Recall and F1 per Class"
            )

            grouped_fig.update_yaxes(range=[0, 1.05])
            grouped_fig.update_traces(textposition="outside")

            show(style_fig(grouped_fig, height=400), "ml_grouped")

        with m2:

            radar = go.Figure()

            for metric, color in zip(
                ["Precision", "Recall", "F1-score"],
                [ACCENT_BLUE, ACCENT_PURPLE, ACCENT_PINK]
            ):
                values = report[metric].tolist()

                radar.add_trace(go.Scatterpolar(
                    r=values + values[:1],
                    theta=report["Sentiment"].tolist()
                    + report["Sentiment"].tolist()[:1],
                    name=metric,
                    fill="toself",
                    opacity=0.5,
                    line=dict(color=color)
                ))

            radar.update_layout(
                title="Class Performance Radar",
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(
                        range=[0, 1],
                        gridcolor="rgba(148,163,184,.2)"
                    )
                )
            )

            show(style_fig(radar, height=400), "ml_radar")

        s1, s2 = st.columns([1, 1])

        with s1:

            support_fig = go.Figure(go.Pie(
                labels=report["Sentiment"],
                values=report["Support"],
                hole=0.55,
                marker=dict(
                    colors=[
                        SENTIMENT_COLORS[s] for s in report["Sentiment"]
                    ],
                    line=dict(color="#0a1428", width=3)
                ),
                textinfo="label+percent"
            ))

            support_fig.update_layout(title="Test Set Class Balance")

            show(style_fig(support_fig, height=360), "ml_support")

            st.caption(
                "Neutral reviews are only about 8.5% of the test data, "
                "which is one reason its scores are lower."
            )

        with s2:

            st.markdown("### Classification Report")

            st.dataframe(
                report,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Precision": st.column_config.ProgressColumn(
                        "Precision", min_value=0, max_value=1, format="%.2f"
                    ),
                    "Recall": st.column_config.ProgressColumn(
                        "Recall", min_value=0, max_value=1, format="%.2f"
                    ),
                    "F1-score": st.column_config.ProgressColumn(
                        "F1-score", min_value=0, max_value=1, format="%.2f"
                    )
                }
            )

            st.markdown("### Model Information")

            st.markdown("""
            - **Algorithm:** Logistic Regression
            - **Text Representation:** TF-IDF
            - **Training Strategy:** Train + validation data
            - **Final Evaluation:** Independent test data
            - **Dataset Domain:** Smartphone customer reviews
            """)

        # --- Strongest words per class from the model weights ---

        terms = top_terms_per_class(model, vectorizer, 12)

        if terms is not None and not terms.empty:

            st.markdown("### What the Model Has Learned")

            term_columns = st.columns(len(terms["Sentiment"].unique()))

            for column, sentiment in zip(
                term_columns, terms["Sentiment"].unique()
            ):

                subset = terms[terms["Sentiment"] == sentiment].sort_values(
                    "Weight"
                )

                fig = go.Figure(go.Bar(
                    x=subset["Weight"],
                    y=subset["Word"],
                    orientation="h",
                    marker_color=SENTIMENT_COLORS.get(sentiment, ACCENT_BLUE)
                ))

                fig.update_layout(title=f"Top words → {sentiment}")

                with column:
                    show(
                        style_fig(fig, height=420, legend_below=False),
                        f"ml_terms_{sentiment}"
                    )

        st.warning(
            "Important limitation: Training sentiment labels were "
            "derived from star ratings, not individually annotated "
            "by human reviewers. Neutral classification is weaker "
            "than Positive and Negative classification. Model "
            "predictions are estimates, not guaranteed facts."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px;color:__TEXT__;">
    <h4 style="color:__TEXT__;">SmartInsight AI</h4>
    <p>Smartphone Customer Intelligence Platform</p>
    <p style="font-size:12px;">
        Analyze • Understand • Compare • Discover
    </p>
</div>
""".replace("__TEXT__", TEXT_COLOR), unsafe_allow_html=True)