import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# PAGE CONFIGURATION

st.set_page_config(
    page_title="StockVision AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# PATHS

BASE = Path(__file__).resolve().parent
COLAB = BASE / "outputs" / "colab"
GRAPHS = BASE / "outputs" / "graphs"
DATA = BASE / "data" / "processed"

# LIGHT THEME CSS

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
    color: #172033;
}

[data-testid="stSidebar"] {
    background-color: #E8EFF8;
}

[data-testid="stSidebar"] * {
    color: #172033;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #155EAB;
}

.subtitle {
    font-size: 17px;
    color: #475569;
}

h1, h2, h3, h4 {
    color: #172033 !important;
}

p, label {
    color: #26364D;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #CBD5E1;
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
}

.stButton > button {
    border-radius: 8px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #CBD5E1;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)

# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "AAPL_cleaned.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

@st.cache_data
def load_results():
    return pd.read_csv(COLAB / "model_comparison.csv")

try:
    df = load_data()
    results = load_results()
except Exception as e:
    st.error("Required project files not found.")
    st.exception(e)
    st.stop()

# SIDEBAR

st.sidebar.title("📈 StockVision AI")
st.sidebar.caption("Deep Learning Analytics")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dataset Analysis",
        "🧠 Model Performance",
        "📉 Prediction Analysis",
        "🔮 Stock Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Project:** Stock Price Prediction")
st.sidebar.write("**Company:** Apple Inc. (AAPL)")
st.sidebar.write("**Models:** RNN, LSTM, GRU")

# MAIN TITLE

st.markdown(
    '<div class="main-title">StockVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Apple Stock Price Prediction using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# HOME PAGE

if page == "🏠 Home":

    st.header("Project Overview")

    best = results.loc[results["RMSE"].idxmin()]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", f"{len(df):,}")
    c2.metric("Best Model", best["Model"])
    c3.metric("Best RMSE", f"{best['RMSE']:.3f}")
    c4.metric("Best R² Score", f"{best['R2 Score']:.3f}")

    st.subheader("Historical Closing Price")

    fig = px.line(
        df,
        x="Date",
        y="Close",
        title="Apple Stock Price Trend",
        labels={"Close": "Price (USD)"},
        template="plotly_white"
    )

    fig.update_traces(line_color="#155EAB")

    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)

    with left:

        st.subheader("Model Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="RMSE",
            color="Model",
            text_auto=".3f",
            title="RMSE Comparison",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Best Model")

        st.success(f"Best evaluated model: {best['Model']}")

        st.write(
            "The best model is selected using "
            "the lowest RMSE on the test dataset."
        )

        st.dataframe(
            results.round(4),
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Educational project only. "
        "Predictions are not guaranteed future prices."
    )

# DATASET ANALYSIS

elif page == "📊 Dataset Analysis":

    st.header("Dataset Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Features", len(df.columns))
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.select_dtypes(include="number").describe().round(2),
        use_container_width=True
    )

    st.subheader("Exploratory Data Analysis")

    graph_files = {
        "Closing Price": "closing_price.png",
        "Trading Volume": "trading_volume.png",
        "Price Distribution": "price_distribution.png",
        "Correlation Heatmap": "correlation_heatmap.png",
        "Daily Returns": "daily_returns.png"
    }

    for title, filename in graph_files.items():

        path = GRAPHS / filename

        if path.exists():
            st.markdown(f"### {title}")
            st.image(str(path), use_container_width=True)

# MODEL PERFORMANCE

elif page == "🧠 Model Performance":

    st.header("Deep Learning Model Comparison")

    best = results.loc[results["RMSE"].idxmin()]

    st.success(f"Best Model: {best['Model']}")

    st.subheader("Performance Metrics")

    st.dataframe(
        results.round(4),
        use_container_width=True,
        hide_index=True
    )

    selected_metric = st.selectbox(
        "Select Performance Metric",
        ["RMSE", "MAE", "R2 Score"]
    )

    fig = px.bar(
        results,
        x="Model",
        y=selected_metric,
        color="Model",
        text_auto=".3f",
        title=f"{selected_metric} Comparison",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    comparison_image = COLAB / "model_comparison.png"

    if comparison_image.exists():
        st.subheader("Complete Model Comparison")
        st.image(str(comparison_image), use_container_width=True)

    st.write("**RMSE:** Lower is better.")
    st.write("**MAE:** Lower is better.")
    st.write("**R² Score:** Higher is generally better.")

# PREDICTION ANALYSIS

elif page == "📉 Prediction Analysis":

    st.header("Actual vs Predicted Stock Prices")

    model_name = st.selectbox(
        "Select Deep Learning Model",
        ["Simple RNN", "LSTM", "GRU"]
    )

    image_files = {
        "Simple RNN": "simple_rnn_prediction.png",
        "LSTM": "lstm_prediction.png",
        "GRU": "gru_prediction.png"
    }

    selected = results[results["Model"] == model_name]

    c1, c2, c3 = st.columns(3)

    c1.metric("RMSE", f"{selected['RMSE'].iloc[0]:.3f}")
    c2.metric("MAE", f"{selected['MAE'].iloc[0]:.3f}")
    c3.metric("R² Score", f"{selected['R2 Score'].iloc[0]:.3f}")

    image_path = COLAB / image_files[model_name]

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
    else:
        st.warning("Prediction graph not found.")

# STOCK PREDICTION

elif page == "🔮 Stock Prediction":

    st.header("Next Trading-Day Price Estimate")

    st.warning(
        "Experimental historical-data estimate only. "
        "Not financial advice or a guaranteed price."
    )

    model_name = st.selectbox(
        "Choose Model",
        ["Simple RNN", "LSTM", "GRU"],
        index=1
    )

    st.metric(
        "Latest Dataset Closing Price",
        f"${df['Close'].iloc[-1]:.2f}"
    )

    st.write(
        "Last available dataset date:",
        df["Date"].iloc[-1].date()
    )

    st.write("Model input: Previous 60 closing prices.")

    if st.button("Predict Next Trading Day", type="primary"):

        model_files = {
            "Simple RNN": "simple_rnn.keras",
            "LSTM": "lstm_model.keras",
            "GRU": "gru_model.keras"
        }

        try:

            import joblib
            import tensorflow as tf

            scaler = joblib.load(COLAB / "scaler.pkl")

            model = tf.keras.models.load_model(
                COLAB / model_files[model_name],
                compile=False
            )

            latest = df[["Close"]].tail(60).values

            scaled = scaler.transform(latest)

            X = scaled.reshape(1, 60, 1)

            prediction = model.predict(X, verbose=0)

            price = scaler.inverse_transform(prediction)[0, 0]

            st.success("Prediction generated successfully!")

            st.metric(
                "Estimated Next Trading-Day Closing Price",
                f"${price:.2f}"
            )

            st.caption(
                "Historical estimate following the last "
                "date in the dataset, not a live forecast."
            )

        except Exception as e:

            st.error("Prediction could not run locally.")
            st.exception(e)

# FOOTER

st.divider()

st.caption(
    "StockVision AI | Deep Learning Major Project | "
    "Simple RNN • LSTM • GRU"
)