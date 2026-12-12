
from pathlib import Path
import re
import html
import joblib
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smartphone Sentiment AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "final_logistic_regression_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "final_tfidf_vectorizer.pkl"
LOGO_PATH = BASE_DIR / "assets" / "logo.png.png"

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 20%, rgba(0, 119, 255, 0.17), transparent 35%),
        radial-gradient(circle at 85% 75%, rgba(153, 51, 255, 0.16), transparent 35%),
        linear-gradient(135deg, #050b18, #0a1428, #080d1c);
    color: #f8fafc;
}

/* Animated background glow */

.stApp::before {
    content: "";
    position: fixed;
    width: 550px;
    height: 550px;
    top: 5%;
    left: 20%;
    border-radius: 50%;
    background: rgba(0, 110, 255, 0.10);
    filter: blur(100px);
    animation: ambientGlow 9s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}

@keyframes ambientGlow {
    from {
        transform: translate(-50px, -30px);
        opacity: 0.4;
    }
    to {
        transform: translate(100px, 70px);
        opacity: 0.9;
    }
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: rgba(7, 17, 35, 0.96);
    border-right: 1px solid rgba(96, 165, 250, 0.2);
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Main headings */

h1, h2, h3 {
    color: #f8fafc !important;
}

/* Text area - readable input */

div[data-testid="stTextArea"] textarea,
div[data-baseweb="textarea"] textarea,
textarea {
    background-color: #0b1728 !important;
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
    caret-color: #60a5fa !important;
    border: 1px solid #334e70 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

div[data-testid="stTextArea"] textarea::placeholder,
textarea::placeholder {
    color: #8fa6c2 !important;
    -webkit-text-fill-color: #8fa6c2 !important;
    opacity: 1 !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #38bdf8 !important;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.2) !important;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #087cf0, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(59, 130, 246, 0.35);
}

/* Cards */

.result-card {
    background: linear-gradient(135deg, rgba(18, 38, 68, 0.95), rgba(23, 28, 61, 0.95));
    border: 1px solid rgba(96, 165, 250, 0.35);
    border-radius: 18px;
    padding: 25px;
    margin-top: 15px;
    text-align: center;
}

.result-label {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 10px;
}

.result-value {
    font-size: 34px;
    font-weight: 800;
    margin: 5px 0;
}

.info-card {
    background: rgba(15, 30, 53, 0.85);
    border: 1px solid rgba(96, 165, 250, 0.2);
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

.small-note {
    color: #94a3b8;
    font-size: 13px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND VECTORIZER
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# ==========================================
# TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.warning("Logo not found: assets/logo.png")

    st.markdown("---")

    st.markdown("## 📱 Smartphone Sentiment AI")

    st.markdown(
        "Analyze smartphone customer reviews "
        "using Machine Learning."
    )

    st.markdown("---")

    st.markdown("### 🤖 Model Information")

    st.markdown("""
    **Algorithm:** Logistic Regression

    **Text Features:** TF-IDF

    **Test Accuracy:** 84.91%

    **Macro F1-score:** 0.7082
    """)

    st.markdown("---")

    st.markdown("### 📊 Sentiment Classes")

    st.markdown("🟢 Positive")
    st.markdown("🟡 Neutral")
    st.markdown("🔴 Negative")

    st.markdown("---")

    st.caption("Smartphone Sentiment Analysis Project")


# ==========================================
# HEADER WITH LOGO
# ==========================================

header_col1, header_col2 = st.columns([1, 4])

with header_col1:

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=150)
    else:
        st.markdown("## 📱")

with header_col2:

    st.html("""
    <div style="padding-top: 10px;">
        <h1 style="
            font-size: 38px;
            font-weight: 800;
            margin-bottom: 5px;
            background: linear-gradient(90deg, #38bdf8, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        ">
            Smartphone Sentiment AI
        </h1>

        <p style="color:#a8bad2; font-size:16px;">
            Analyze customer reviews • Understand opinions • Discover sentiment
        </p>
    </div>
    """)

st.markdown("---")


# ==========================================
# HERO SECTION
# ==========================================

st.html("""
<div style="
    text-align:center;
    padding: 22px 10px 15px 10px;
">

    <h2 style="
        font-size: 30px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 10px;
    ">
        Understand What Customers Feel
    </h2>

    <p style="
        color:#a8bad2;
        font-size:16px;
        max-width:750px;
        margin:auto;
        line-height:1.7;
    ">
        Enter a smartphone product review and let our
        Machine Learning model predict whether the
        customer's opinion is Positive, Neutral, or Negative.
    </p>

</div>
""")


# ==========================================
# REVIEW INPUT
# ==========================================

st.markdown("### ✍️ Enter Your Smartphone Review")

review = st.text_area(
    "Write or paste your review below:",
    height=180,
    placeholder="Example: The phone has an excellent camera, great battery life and smooth performance...",
    label_visibility="visible"
)

st.caption("Enter a review in English for sentiment prediction.")

predict_button = st.button(
    "🔍 Analyze Sentiment",
    use_container_width=True
)


# ==========================================
# SENTIMENT PREDICTION
# ==========================================

if predict_button:

    if not review.strip():

        st.warning("Please enter a review before analyzing.")

    else:

        try:

            with st.spinner("Analyzing your review..."):

                model, vectorizer = load_model()

                cleaned_review = clean_text(review)

                transformed_review = vectorizer.transform(
                    [cleaned_review]
                )

                prediction = model.predict(transformed_review)[0]

                probabilities = model.predict_proba(
                    transformed_review
                )[0]

                classes = model.classes_

                probability_data = {
                    str(label): float(probability)
                    for label, probability in zip(classes, probabilities)
                }

            # Sentiment appearance

            sentiment_styles = {
                "Positive": ("🟢", "#22c55e"),
                "Neutral": ("🟡", "#facc15"),
                "Negative": ("🔴", "#ef4444")
            }

            emoji, sentiment_color = sentiment_styles.get(
                prediction,
                ("📊", "#38bdf8")
            )

            st.markdown("---")

            st.markdown("## 📊 Analysis Result")

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        PREDICTED SENTIMENT
                    </div>

                    <div class="result-value"
                         style="color:{sentiment_color};">
                        {emoji} {html.escape(str(prediction))}
                    </div>

                    <div style="color:#a8bad2; font-size:14px;">
                        Smartphone Review Analysis
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Probability chart

            st.markdown("### 📈 Sentiment Probability")

            display_order = [
                "Positive",
                "Neutral",
                "Negative"
            ]

            for sentiment in display_order:

                probability = probability_data.get(
                    sentiment,
                    0.0
                )

                if sentiment == "Positive":
                    color_emoji = "🟢"
                elif sentiment == "Neutral":
                    color_emoji = "🟡"
                else:
                    color_emoji = "🔴"

                st.markdown(
                    f"**{color_emoji} {sentiment}: "
                    f"{probability * 100:.2f}%**"
                )

                st.progress(probability)

            # Review preview

            with st.expander("📝 View Your Submitted Review"):

                st.write(review)

            st.success("Sentiment analysis completed successfully!")

        except FileNotFoundError as error:

            st.error(
                "Model files or logo-related files could not be found. "
                "Please check the project folder paths."
            )

            st.code(str(error))

        except Exception as error:

            st.error("An error occurred during prediction.")

            st.code(str(error))


# ==========================================
# MODEL PERFORMANCE INFORMATION
# ==========================================

st.markdown("---")

with st.expander("📚 About the Machine Learning Model"):

    st.markdown("### Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", "84.91%")

    with col2:
        st.metric("Macro F1-score", "0.7082")

    with col3:
        st.metric("Test Reviews", "4,785")

    st.markdown("""
    **Model:** Logistic Regression

    **Feature Extraction:** TF-IDF Vectorization

    **Training Data:** Smartphone customer reviews

    **Final Evaluation:** Independent test dataset
    """)

    st.info(
        "Important limitation: Sentiment labels in the training "
        "dataset were derived from star ratings. They were not "
        "individually annotated by human reviewers. Therefore, "
        "predictions should be interpreted as model estimates."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.html("""
<div style="
    text-align:center;
    padding: 20px 5px;
    color:#94a3b8;
">

    <h4 style="color:#cbd5e1;">
        📱 Smartphone Sentiment AI
    </h4>

    <p style="font-size:13px;">
        Powered by Machine Learning and Natural Language Processing
    </p>

    <p style="font-size:12px;">
        Analyze • Understand • Decide
    </p>

</div>
""")
