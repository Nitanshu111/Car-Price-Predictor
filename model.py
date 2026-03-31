import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px



# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# CUSTOM CSS
# ---------------------------
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #f8fbff 0%, #eef4ff 100%);
    }

    .title-box {
        background: linear-gradient(90deg, #0f172a, #1d4ed8);
        padding: 1.5rem 2rem;
        border-radius: 18px;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
        margin-bottom: 1.2rem;
    }

    

    .metric-card {
        background: linear-gradient(135deg, #1e3a8a, #2563eb);
        padding: 1.2rem;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0,0,0,0.12);
        color: white !important;
    }

    .metric-card h2, .metric-card h4, .metric-card p {
        color: white !important;
        margin: 0;
    }

    .small-note {
        color: #475569;
        font-size: 0.95rem;
    }

    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3rem;
        font-size: 1rem;
        font-weight: 600;
        background: linear-gradient(90deg, #2563eb, #1e40af);
        color: white;
        border: none;
    }

    .stButton>button:hover {
        background: linear-gradient(90deg, #1e40af, #1d4ed8);
        color: white;
    }

    .stSelectbox label, .stNumberInput label {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# LOAD MODEL + SCALER
# ---------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("ridge_model.pkl")
    return scaler, model

scaler, model = load_artifacts()
feature_names = list(scaler.feature_names_in_)

# ---------------------------
# SIDEBAR
# ---------------------------
st.sidebar.markdown("## ⚙️ About This App")
st.sidebar.info(
    """
    This app predicts *car price* using a trained *Lasso Regression model*.

    It uses:
    - Numerical car specifications
    - Car body type
    - Drive wheel type
    - Engine location
    - Engine type
    - Cylinder number
    """
)

st.sidebar.markdown("## 🎯 Tips")
st.sidebar.write("""
- Use realistic values for better predictions.
- One category is selected automatically for encoded features.
- You can compare how specs impact predicted price.
""")

# ---------------------------
# TITLE
# ---------------------------
st.markdown("""
<div class="title-box">
    <h1 style="margin-bottom:0;">🚗 Car Price Prediction Dashboard</h1>
    <p style="margin-top:0.5rem; font-size:1.05rem;">
        Smart, clean and interactive UI powered by your trained ML model
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------
# INPUT AREA
# ---------------------------
left, right = st.columns([1.4, 1])

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔢 Enter Numerical Specifications")

    c1, c2 = st.columns(2)

    with c1:
        symboling = st.number_input("Symboling", value=1, step=1)
        wheelbase = st.number_input("Wheelbase", value=95.0, step=0.1)
        carlength = st.number_input("Car Length", value=170.0, step=0.1)
        carwidth = st.number_input("Car Width", value=65.0, step=0.1)

    with c2:
        curbweight = st.number_input("Curb Weight", value=2500.0, step=1.0)
        enginesize = st.number_input("Engine Size", value=120.0, step=1.0)
        horsepower = st.number_input("Horsepower", value=100.0, step=1.0)
        citympg = st.number_input("City MPG", value=30.0, step=1.0)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🚘 Select Vehicle Categories")

    col1, col2 = st.columns(2)

    with col1:
        selected_carbody = st.selectbox(
            "Car Body",
            ["convertible", "hardtop", "hatchback", "sedan", "wagon"]
        )

        selected_drivewheel = st.selectbox(
            "Drive Wheel",
            ["4wd", "fwd", "rwd"]
        )

        selected_enginelocation = st.selectbox(
            "Engine Location",
            ["front", "rear"]
        )

    with col2:
        selected_enginetype = st.selectbox(
            "Engine Type",
            ["dohc", "dohcv", "l", "ohc", "ohcf", "ohcv", "rotor"]
        )

        selected_cylindernumber = st.selectbox(
            "Cylinder Number",
            ["eight", "five", "four", "six", "three", "twelve", "two"]
        )

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📌 Live Input Summary")

    st.write(f"*Symboling:* {symboling}")
    st.write(f"*Wheelbase:* {wheelbase}")
    st.write(f"*Car Length:* {carlength}")
    st.write(f"*Car Width:* {carwidth}")
    st.write(f"*Curb Weight:* {curbweight}")
    st.write(f"*Engine Size:* {enginesize}")
    st.write(f"*Horsepower:* {horsepower}")
    st.write(f"*City MPG:* {citympg}")
    st.write(f"*Car Body:* {selected_carbody}")
    st.write(f"*Drive Wheel:* {selected_drivewheel}")
    st.write(f"*Engine Location:* {selected_enginelocation}")
    st.write(f"*Engine Type:* {selected_enginetype}")
    st.write(f"*Cylinder Number:* {selected_cylindernumber}")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------
# BUILD INPUT DATAFRAME
# ---------------------------
input_data = {feature: 0 for feature in feature_names}

# Fill numeric inputs safely if they exist in feature list
numeric_inputs = {
    "symboling": symboling,
    "wheelbase": wheelbase,
    "carlength": carlength,
    "carwidth": carwidth,
    "curbweight": curbweight,
    "enginesize": enginesize,
    "horsepower": horsepower,
    "citympg": citympg
}

for col, val in numeric_inputs.items():
    if col in input_data:
        input_data[col] = val

# One-hot encoded category columns
selected_columns = [
    f"carbody_{selected_carbody}",
    f"drivewheel_{selected_drivewheel}",
    f"enginelocation_{selected_enginelocation}",
    f"enginetype_{selected_enginetype}",
    f"cylindernumber_{selected_cylindernumber}"
]

for col in selected_columns:
    if col in input_data:
        input_data[col] = 1

input_df = pd.DataFrame([input_data])

# ---------------------------
# PREDICTION BUTTON
# ---------------------------
predict_btn = st.button("🚀 Predict Car Price")

# ---------------------------
# PREDICTION RESULT
# ---------------------------
if predict_btn:
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    st.markdown("## 📊 Prediction Result")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #1e3a8a, #2563eb);
            padding: 25px;
            border-radius: 18px;
            text-align: center;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        ">
            <h4 style="color:white; margin-bottom:10px;">💰 Predicted Price</h4>
            <h2 style="color:white; font-size:32px;">₹ {prediction:,.2f}</h2>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        price_level = "Budget" if prediction < 10000 else "Mid Range" if prediction < 25000 else "Premium"
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #0f766e, #14b8a6);
            padding: 25px;
            border-radius: 18px;
            text-align: center;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        ">
            <h4 style="color:white; margin-bottom:10px;">🏷️ Segment</h4>
            <h2 style="color:white; font-size:32px;">{price_level}</h2>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        perf_score = (horsepower + enginesize) / 2
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #7c3aed, #a855f7);
            padding: 25px;
            border-radius: 18px;
            text-align: center;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        ">
            <h4 style="color:white; margin-bottom:10px;">⚡ Performance Score</h4>
            <h2 style="color:white; font-size:32px;">{perf_score:.1f}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------
    # FEATURE VISUALIZATION
    # ---------------------------
    chart_df = pd.DataFrame({
        "Feature": ["Horsepower", "Engine Size", "City MPG", "Curb Weight"],
        "Value": [horsepower, enginesize, citympg, curbweight]
    })

    fig = px.bar(
        chart_df,
        x="Feature",
        y="Value",
        text="Value",
        title="Selected Car Feature Overview"
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # RAW INPUT DATA
    # ---------------------------
    with st.expander("🔍 View Model Input Data"):
        st.dataframe(input_df, use_container_width=True)

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("---")
st.markdown(
    "<p class='small-note'>Built with ❤️ using Streamlit, Scikit-learn and Plotly</p>",
    unsafe_allow_html=True
)