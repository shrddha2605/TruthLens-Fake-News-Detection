
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from pathlib import Path
from preprocess import clean_text

from database import (
    save_prediction,
    get_history,
    clear_history,
    get_total_predictions
)


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TruthLens | Fake News Detection",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
DATA_PATH = BASE_DIR / "data" / "dashboard_news.csv"
RESULT_PATH = BASE_DIR / "results" / "model_comparison.csv"
MATRIX_PATH = BASE_DIR / "results" / "confusion_matrix.png"


# =====================================================
# 2. LOAD PROJECT FILES
# =====================================================

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


@st.cache_data
def load_dataset():
    """
    The training dataset is optional at deployment time.
    It is intentionally excluded from GitHub because it is very large.
    Prediction still works using the saved model and TF-IDF vectorizer.
    """
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame(columns=["label"])


@st.cache_data
def load_results():
    return pd.read_csv(RESULT_PATH)


# The original CSV dataset is optional. The deployed app only needs
# the trained model, TF-IDF vectorizer, and model comparison results.
required_files = [
    MODEL_PATH,
    VECTORIZER_PATH,
    RESULT_PATH
]

missing_files = [
    str(file) for file in required_files
    if not file.exists()
]

if missing_files:
    st.error("Required project files are missing.")

    for file in missing_files:
        st.write(file)

    st.stop()


try:
    model, vectorizer = load_models()
    df = load_dataset()
    results = load_results()

except Exception as error:
    st.error(f"Error loading project: {error}")
    st.stop()


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #050505 !important;
    color: #FFFFFF !important;
}

[data-testid="stHeader"] {
    background-color: #050505 !important;
}

[data-testid="stSidebar"] {
    background-color: #101010 !important;
    border-right: 1px solid #303030;
}

[data-testid="stSidebar"] > div {
    background-color: #101010 !important;
}

[data-testid="stSidebar"] h1 {
    color: #3B82F6 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #E5E5E5 !important;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

.main-heading {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.sub-heading {
    color: #A3A3A3;
    font-size: 15px;
    margin-bottom: 28px;
}

.section-heading {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 18px;
}

/* METRIC CARDS */

.metric-card {
    background: #171717;
    border: 1px solid #303030;
    border-radius: 14px;
    padding: 23px 18px;
    min-height: 125px;
    transition: 0.2s;
}

.metric-card:hover {
    border-color: #555555;
    transform: translateY(-3px);
}

.metric-label {
    color: #B3B3B3;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
}

.blue { color: #3B82F6 !important; }
.red { color: #EF4444 !important; }
.green { color: #22C55E !important; }
.yellow { color: #EAB308 !important; }
.purple { color: #A78BFA !important; }

/* BUTTONS */

.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 45px;
}

.stButton > button:hover {
    background-color: #1D4ED8 !important;
    border: 1px solid #60A5FA !important;
}

/* TEXT AREA */

.stTextArea textarea {
    background-color: #171717 !important;
    color: #FFFFFF !important;
    border: 1px solid #404040 !important;
    border-radius: 10px !important;
}

.stTextArea textarea::placeholder {
    color: #858585 !important;
}

.stTextArea label {
    color: #FFFFFF !important;
}

/* CHARTS */

[data-testid="stPlotlyChart"] {
    background-color: #050505;
    border: 1px solid #252525;
    border-radius: 12px;
    padding: 8px;
}

/* DARK TABLE */

[data-testid="stDataFrame"] {
    background-color: #171717 !important;
    border: 1px solid #404040 !important;
    border-radius: 10px;
}

[data-testid="stDataFrame"] * {
    color: #FFFFFF !important;
}

/* STATUS CARD */

.status-card {
    background: #123321;
    border: 1px solid #22C55E;
    border-radius: 10px;
    padding: 14px;
    color: #FFFFFF;
    font-weight: 600;
}

/* INFORMATION CARD */

.info-card {
    background: #171717;
    border: 1px solid #3B82F6;
    border-radius: 10px;
    padding: 16px;
    color: #E5E5E5;
    line-height: 1.6;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #A3A3A3;
    font-size: 12px;
    padding: 20px;
}

hr {
    border-color: #303030 !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. REUSABLE UI COMPONENTS
# =====================================================

def metric_card(label, value, color, icon):

    html = f"""
    <div class="metric-card">
        <div class="metric-label">
            {icon} &nbsp; {label}
        </div>
        <div class="metric-value {color}">
            {value}
        </div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


def page_heading(title, subtitle):

    st.markdown(
        f'<div class="main-heading">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="sub-heading">{subtitle}</div>',
        unsafe_allow_html=True
    )


def info_card(message):

    st.markdown(
        f'<div class="info-card">{message}</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 5. DATASET STATISTICS
# =====================================================

total_articles = len(df)

if total_articles > 0 and "label" in df.columns:
    fake_count = int((df["label"] == 0).sum())
    real_count = int((df["label"] == 1).sum())
    dataset_available = True
else:
    fake_count = 0
    real_count = 0
    dataset_available = False

accuracy_row = results[
    results["Model"] == "Logistic Regression"
]

if not accuracy_row.empty:
    model_accuracy = (
        float(accuracy_row.iloc[0]["Accuracy"]) * 100
    )
else:
    model_accuracy = 0


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        '<h1>🔎 TruthLens</h1>',
        unsafe_allow_html=True
    )

    st.caption("AI-POWERED NEWS VERIFICATION")

    st.divider()

    st.markdown("### MENU")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Detect News",
            "Prediction History",
            "Model Analytics",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🧠 AI ENGINE")

    st.markdown("""
    <div class="status-card">
        ● Model loaded successfully
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.caption("Python | NLP | Machine Learning")

    st.divider()

    st.caption("TruthLens Version 1.0")


# =====================================================
# 7. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    page_heading(
        "Dashboard Overview 👋",
        "Welcome to TruthLens. Monitor news analysis and model performance."
    )

    st.markdown(
        '<div class="section-heading">📊 Dataset Statistics</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL ARTICLES",
            f"{total_articles:,}" if dataset_available else "N/A",
            "blue",
            "📰"
        )

    with c2:
        metric_card(
            "FAKE ARTICLES",
            f"{fake_count:,}" if dataset_available else "N/A",
            "red",
            "🚨"
        )

    with c3:
        metric_card(
            "REAL ARTICLES",
            f"{real_count:,}" if dataset_available else "N/A",
            "green",
            "✅"
        )

    with c4:
        metric_card(
            "MODEL ACCURACY",
            f"{model_accuracy:.2f}%",
            "yellow",
            "🎯"
        )

    st.markdown(
        '<div class="section-heading">📈 News Distribution</div>',
        unsafe_allow_html=True
    )

    if dataset_available:
        col1, col2 = st.columns(2)

        with col1:

            chart_data = pd.DataFrame({
                "News Type": ["Fake News", "Real News"],
                "Articles": [fake_count, real_count]
            })

            fig = px.bar(
                chart_data,
                x="News Type",
                y="Articles",
                color="News Type",
                text="Articles",
                color_discrete_map={
                    "Fake News": "#EF4444",
                    "Real News": "#22C55E"
                },
                template="plotly_dark"
            )

            fig.update_layout(
                title="Fake vs Real Articles",
                paper_bgcolor="#050505",
                plot_bgcolor="#111111",
                font=dict(color="#FFFFFF", size=14),
                showlegend=False,
                xaxis=dict(
                    title="News Type",
                    gridcolor="#333333"
                ),
                yaxis=dict(
                    title="Articles",
                    gridcolor="#333333"
                )
            )

            fig.update_traces(
                texttemplate="%{text:,}",
                textposition="outside",
                textfont=dict(color="#FFFFFF")
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            pie_data = pd.DataFrame({
                "News Type": ["Fake News", "Real News"],
                "Articles": [fake_count, real_count]
            })

            fig2 = px.pie(
                pie_data,
                names="News Type",
                values="Articles",
                color="News Type",
                color_discrete_map={
                    "Fake News": "#EF4444",
                    "Real News": "#22C55E"
                },
                hole=0.55,
                template="plotly_dark"
            )

            fig2.update_layout(
                title="Dataset Composition",
                paper_bgcolor="#050505",
                plot_bgcolor="#050505",
                font=dict(color="#FFFFFF", size=14)
            )

            fig2.update_traces(
                textfont=dict(color="#FFFFFF"),
                textinfo="percent"
            )

            st.plotly_chart(fig2, use_container_width=True)
    else:
        info_card(
            "📁 The original training CSV is not included in the cloud deployment. "
            "News detection remains available; dataset distribution charts will "
            "appear when the CSV is added."
        )

    st.markdown(
        '<div class="section-heading">📋 Dataset Summary</div>',
        unsafe_allow_html=True
    )

    s1, s2 = st.columns(2)

    with s1:
        metric_card(
            "FAKE NEWS PERCENTAGE",
            f"{fake_count / total_articles * 100:.2f}%" if dataset_available else "N/A",
            "red",
            "🚨"
        )

    with s2:
        metric_card(
            "REAL NEWS PERCENTAGE",
            f"{real_count / total_articles * 100:.2f}%" if dataset_available else "N/A",
            "green",
            "✅"
        )

    st.write("")

    metric_card(
        "TOTAL ANALYZED NEWS",
        f"{get_total_predictions():,}",
        "purple",
        "📜"
    )

    st.write("")

    info_card(
        "ℹ️ TruthLens identifies patterns learned from its training "
        "dataset. A prediction is not independent verification of factual accuracy."
    )


# =====================================================
# 8. DETECT NEWS PAGE
# =====================================================

elif page == "Detect News":

    page_heading(
        "🔍 Fake News Detection",
        "Analyze a news article using our trained Machine Learning model."
    )

    st.markdown("### 📝 Enter News Article")

    news_text = st.text_area(
        "News content",
        height=250,
        placeholder="Paste your complete news article here...",
        label_visibility="collapsed",
        key="news_input"
    )

    st.caption(
        "Tip: Use the complete news article for better text analysis."
    )

    analyze = st.button(
        "🔍 Analyze News",
        use_container_width=True
    )

    if analyze:

        if len(news_text.strip()) < 50:

            st.warning(
                "Please enter a news article with at least 50 characters."
            )

        else:

            with st.spinner("Analyzing news article..."):

                cleaned_text = clean_text(news_text)

                if not cleaned_text.strip():

                    st.warning(
                        "No meaningful text found. Please try another article."
                    )

                else:

                    transformed_text = vectorizer.transform(
                        [cleaned_text]
                    )

                    prediction = int(
                        model.predict(transformed_text)[0]
                    )

                    probabilities = model.predict_proba(
                        transformed_text
                    )[0]

                    classes = list(model.classes_)

                    fake_probability = (
                        float(probabilities[classes.index(0)]) * 100
                    )

                    real_probability = (
                        float(probabilities[classes.index(1)]) * 100
                    )

                    confidence = (
                        fake_probability
                        if prediction == 0
                        else real_probability
                    )

                    prediction_label = (
                        "Fake News"
                        if prediction == 0
                        else "Real News"
                    )

                    # SAVE TO SQLITE

                    save_prediction(
                        news_text,
                        prediction_label,
                        fake_probability,
                        real_probability,
                        confidence
                    )

                    st.success(
                        "Prediction analyzed and saved successfully!"
                    )

                    st.divider()

                    st.markdown("### 📊 Analysis Result")

                    if prediction == 0:

                        st.markdown("""
                        <div class="metric-card">
                            <div class="metric-label">
                                PREDICTION RESULT
                            </div>
                            <div class="metric-value red">
                                🚨 FAKE NEWS
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    else:

                        st.markdown("""
                        <div class="metric-card">
                            <div class="metric-label">
                                PREDICTION RESULT
                            </div>
                            <div class="metric-value green">
                                ✅ REAL NEWS
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("### 🎯 Prediction Confidence")

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        float(confidence / 100)
                    )

                    st.markdown("### 📌 Class Probabilities")

                    p1, p2 = st.columns(2)

                    with p1:
                        metric_card(
                            "FAKE NEWS PROBABILITY",
                            f"{fake_probability:.2f}%",
                            "red",
                            "🚨"
                        )

                    with p2:
                        metric_card(
                            "REAL NEWS PROBABILITY",
                            f"{real_probability:.2f}%",
                            "green",
                            "✅"
                        )

                    st.write("")

                    info_card(
                        "The confidence score represents the model's estimated "
                        "probability. It does not prove that the article is true or false."
                    )


# =====================================================
# 9. PREDICTION HISTORY PAGE
# =====================================================

elif page == "Prediction History":

    page_heading(
        "📜 Prediction History",
        "View and manage previously analyzed news articles."
    )

    history = get_history()

    total = len(history)

    fake_total = sum(
        1 for record in history
        if record[2] == "Fake News"
    )

    real_total = sum(
        1 for record in history
        if record[2] == "Real News"
    )

    # HISTORY STATISTICS

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL PREDICTIONS",
            f"{total:,}",
            "blue",
            "📊"
        )

    with c2:
        metric_card(
            "FAKE NEWS",
            f"{fake_total:,}",
            "red",
            "🚨"
        )

    with c3:
        metric_card(
            "REAL NEWS",
            f"{real_total:,}",
            "green",
            "✅"
        )

    st.divider()

    st.markdown("### 📋 Previous Predictions")

    if history:

        history_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "News Text",
                "Prediction",
                "Fake Probability",
                "Real Probability",
                "Confidence",
                "Date"
            ]
        )

        display_df = history_df.copy()

        # FORMAT PROBABILITIES TO TWO DECIMAL PLACES

        for column in [
            "Fake Probability",
            "Real Probability",
            "Confidence"
        ]:

            display_df[column] = display_df[column].map(
                lambda value: f"{float(value):.2f}%"
            )

        # SHORTEN ARTICLE TEXT

        display_df["News Text"] = (
            display_df["News Text"].apply(
                lambda value: (
                    value[:100] + "..."
                    if len(value) > 100
                    else value
                )
            )
        )

        display_df = display_df.drop(
            columns=["ID"]
        )

        display_df = display_df.rename(
            columns={
                "Fake Probability": "Fake %",
                "Real Probability": "Real %",
                "Confidence": "Confidence %",
                "Date": "Prediction Date"
            }
        )

        # DARK TABLE STYLING

        styled_history = (
            display_df.style
            .set_properties(**{
                "background-color": "#171717",
                "color": "#FFFFFF",
                "border-color": "#404040",
                "padding": "12px"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#252525"),
                        ("color", "#FFFFFF"),
                        ("font-weight", "bold"),
                        ("border-color", "#404040"),
                        ("padding", "12px")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#171717"),
                        ("color", "#FFFFFF"),
                        ("border-color", "#404040")
                    ]
                }
            ])
        )

        st.dataframe(
            styled_history,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ARTICLE DETAILS

        st.markdown("### 🔎 View Article Details")

        selected_id = st.selectbox(
            "Select prediction ID",
            history_df["ID"].tolist()
        )

        selected_record = next(
            record for record in history
            if record[0] == selected_id
        )

        st.text_area(
            "Original News Article",
            value=selected_record[1],
            height=150,
            disabled=True,
            key="history_article"
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown("**Prediction**")

            if selected_record[2] == "Fake News":

                st.markdown(
                    '<h3 style="color:#EF4444;">🚨 FAKE NEWS</h3>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<h3 style="color:#22C55E;">✅ REAL NEWS</h3>',
                    unsafe_allow_html=True
                )

        with result_col2:

            st.markdown("**Prediction Confidence**")

            st.markdown(
                f'<h3 style="color:#EAB308;">'
                f'{float(selected_record[5]):.2f}%</h3>',
                unsafe_allow_html=True
            )

        st.write(
            "**Fake Probability:**",
            f"{float(selected_record[3]):.2f}%"
        )

        st.write(
            "**Real Probability:**",
            f"{float(selected_record[4]):.2f}%"
        )

        st.write(
            "**Prediction Date:**",
            selected_record[6]
        )

        st.divider()

        # DOWNLOAD HISTORY

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Prediction History",
            data=csv_data,
            file_name="truthlens_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.write("")

        # CLEAR HISTORY

        with st.expander("🗑️ Manage Prediction History"):

            st.warning(
                "This action will permanently delete all saved predictions."
            )

            confirm_delete = st.checkbox(
                "I understand and want to delete all prediction records."
            )

            if st.button(
                "Delete All History",
                disabled=not confirm_delete,
                use_container_width=True
            ):

                clear_history()

                st.success(
                    "Prediction history cleared successfully!"
                )

                st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Analyze your first news article to see it here."
        )

        info_card(
            "📌 Your analyzed articles, predictions and confidence "
            "scores will automatically appear here."
        )


# =====================================================
# 10. MODEL ANALYTICS PAGE
# =====================================================

elif page == "Model Analytics":

    page_heading(
        "📈 Model Analytics",
        "Compare machine learning algorithms and evaluate their performance."
    )

    st.markdown("### 🧠 Algorithm Comparison")

    styled_results = (
        results.style
        .format({
            column: "{:.4f}"
            for column in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]
            if column in results.columns
        })
        .set_properties(**{
            "background-color": "#171717",
            "color": "#FFFFFF",
            "border-color": "#404040"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#252525"),
                    ("color", "#FFFFFF"),
                    ("font-weight", "bold"),
                    ("border-color", "#404040")
                ]
            }
        ])
    )

    st.dataframe(
        styled_results,
        use_container_width=True,
        hide_index=True
    )

    # PERFORMANCE CHART

    st.markdown("### 📊 Performance Comparison")

    numeric_columns = [
        column for column in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
        if column in results.columns
    ]

    chart_results = results.melt(
        id_vars="Model",
        value_vars=numeric_columns,
        var_name="Metric",
        value_name="Score"
    )

    fig3 = px.bar(
        chart_results,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            "#3B82F6",
            "#EF4444",
            "#22C55E",
            "#EAB308"
        ],
        template="plotly_dark"
    )

    fig3.update_layout(
        title="Machine Learning Model Performance",
        paper_bgcolor="#050505",
        plot_bgcolor="#111111",
        font=dict(color="#FFFFFF", size=14),
        yaxis=dict(
            range=[0, 1.05],
            gridcolor="#333333"
        ),
        xaxis=dict(
            gridcolor="#333333"
        )
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # CONFUSION MATRIX

    st.markdown("### 🔲 Confusion Matrix")

    if MATRIX_PATH.exists():

        st.image(
            str(MATRIX_PATH),
            caption="Logistic Regression Confusion Matrix",
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix is not available."
        )

    st.caption(
        "Evaluation metrics are calculated on the held-out test dataset."
    )


# =====================================================
# 11. ABOUT PAGE
# =====================================================

elif page == "About":

    page_heading(
        "ℹ️ About TruthLens",
        "AI-powered Fake News Detection System"
    )

    st.markdown("### 🎯 Project Objective")

    st.write(
        "TruthLens is a Fake News Detection System developed using "
        "Python, Natural Language Processing and Machine Learning. "
        "It analyzes news article text and predicts whether its patterns "
        "resemble fake or real news in the training dataset."
    )

    st.markdown("### ⚙️ Technologies Used")

    tech1, tech2 = st.columns(2)

    with tech1:

        st.markdown("""
        - 🐍 Python
        - 📚 Pandas
        - 📝 NLTK
        - 🔢 TF-IDF
        - ⚙️ Scikit-learn
        """)

    with tech2:

        st.markdown("""
        - 📊 Logistic Regression
        - 🧠 Multinomial Naive Bayes
        - 📈 Linear SVM
        - 🎨 Streamlit
        - 🗄️ SQLite
        """)

    st.markdown("### 🔬 Project Workflow")

    st.markdown("""
    1. Dataset collection.
    2. Text preprocessing using NLTK.
    3. TF-IDF feature extraction.
    4. Machine Learning model training.
    5. Model evaluation and comparison.
    6. Fake and Real news prediction.
    7. Prediction history using SQLite.
    """)

    st.markdown("### 👩‍💻 Project Information")

    info_card(
        "TruthLens is an educational project demonstrating "
        "Natural Language Processing and Machine Learning "
        "for news text classification."
    )

    st.write("")

    st.warning(
        "This application is not a professional fact-checking service. "
        "Always verify important information through reliable sources."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    🔎 TruthLens | AI-Powered Fake News Detection System
    <br><br>
    Built with Python • NLP • Machine Learning • Streamlit
    <br>
    Version 1.0
</div>
""", unsafe_allow_html=True)
