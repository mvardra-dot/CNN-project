import streamlit as st
import numpy as np
import pandas as pd
import os
from datetime import datetime
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="AI Vehicle Damage Assessment System",
    page_icon="🚘",
    layout="wide"
)

# ======================================================
# LOAD MODEL
# ======================================================

model = load_model("vehicle_damage_model.keras")

# ======================================================
# CUSTOM CSS
# ======================================================

st.markdown("""
<style>

.stApp{
    background:
    radial-gradient(circle at top left,
    rgba(37,99,235,0.35) 0%,
    transparent 30%),

    radial-gradient(circle at bottom right,
    rgba(8,145,178,0.28) 0%,
    transparent 30%),

    radial-gradient(circle at center,
    rgba(30,64,175,0.12) 0%,
    transparent 40%),

    linear-gradient(
    135deg,
    #020617 0%,
    #0f172a 45%,
    #111827 100%
    );

    color:white;
}

h1,h2,h3,h4,h5,h6,p,label{
    color:white;
}

.block-container{
    padding-top:2rem;
    max-width:1400px;
}

[data-testid="stSidebar"]{
    background-color: rgba(15,23,42,0.7);
    backdrop-filter: blur(10px);
}

.glass-card{
    background: rgba(255,255,255,0.08);
    border-radius:20px;
    padding:25px;
    text-align:center;
    border:1px solid rgba(255,255,255,0.15);
    box-shadow:0 8px 32px rgba(0,0,0,0.25);
    backdrop-filter:blur(14px);
    transition:0.3s ease;
}

.glass-card:hover{
    transform:translateY(-5px);
}

.result-good{
    background:rgba(5,46,22,0.35);
    border-radius:20px;
    padding:30px;
    text-align:center;
    border:1px solid rgba(34,197,94,0.6);
}

.result-bad{
    background:rgba(69,10,10,0.35);
    border-radius:20px;
    padding:30px;
    text-align:center;
    border:1px solid rgba(239,68,68,0.6);
}

.stProgress > div > div > div{
    background-color:#38bdf8;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# HEADER
# ======================================================

st.title("🚘 AI Vehicle Damage Assessment System")
st.caption("Deep Learning Powered Vehicle Inspection Platform")

st.markdown("""
This AI system uses **CNN + MobileNetV2 Transfer Learning**
to automatically inspect vehicle images and determine whether
damage is present.
""")

st.write("")

# ======================================================
# MAIN LAYOUT
# ======================================================

left, right = st.columns([1,1])

# ======================================================
# LEFT SIDE
# ======================================================

with left:

    st.subheader("📤 Upload Vehicle Image")

    uploaded_file = st.file_uploader(
        "Choose Vehicle Image",
        type=["jpg","jpeg","png"]
    )

    if uploaded_file is not None:

        img = Image.open(uploaded_file)

        st.image(
            img,
            use_container_width=True
        )

# ======================================================
# RIGHT SIDE
# ======================================================

with right:

    st.subheader("🧠 AI Prediction")

    if uploaded_file is not None:

        processed_img = img.resize((224,224))

        img_array = image.img_to_array(processed_img)

        img_array = np.expand_dims(img_array, axis=0)

        img_array = img_array / 255.0

        prediction = model.predict(img_array)

        confidence = float(prediction[0][0])

        # Class Mapping
        # 00-damage = 0
        # 01-whole = 1

        if confidence > 0.5:

            final_confidence = confidence

            status = "Whole Vehicle"
            recommendation = "No repair required"

            st.markdown("""
            <div class="result-good">
            <h1>✅ Whole Vehicle</h1>
            <h3>No visible damage detected</h3>
            </div>
            """, unsafe_allow_html=True)

        else:

            final_confidence = 1 - confidence

            status = "Damaged Vehicle"
            recommendation = "Vehicle inspection recommended"

            st.markdown("""
            <div class="result-bad">
            <h1>⚠ Damaged Vehicle</h1>
            <h3>Vehicle damage detected</h3>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        st.progress(final_confidence)

        st.subheader(
            f"Confidence : {final_confidence*100:.2f}%"
        )

        # ======================================================
        # INSPECTION SUMMARY
        # ======================================================

        st.markdown("### 📋 Inspection Summary")

        summary_df = pd.DataFrame({
            "Parameter":[
                "Status",
                "Confidence",
                "Recommendation"
            ],
            "Result":[
                status,
                f"{final_confidence*100:.2f}%",
                recommendation
            ]
        })

        st.table(summary_df)

        # ======================================================
        # SAVE HISTORY
        # ======================================================

        record = {
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Result": status,
            "Confidence": round(final_confidence*100,2)
        }

        history_df = pd.DataFrame([record])

        if os.path.exists("history.csv"):
            history_df.to_csv(
                "history.csv",
                mode="a",
                header=False,
                index=False
            )
        else:
            history_df.to_csv(
                "history.csv",
                index=False
            )

    else:

        st.info(
            "Upload a vehicle image to start AI inspection."
        )

# ======================================================
# KPI CARDS
# ======================================================

st.write("")
st.write("")

m1,m2,m3,m4 = st.columns(4)

with m1:
    st.markdown("""
    <div class="glass-card">
    <h3>🎯 Accuracy</h3>
    <h2>96%+</h2>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="glass-card">
    <h3>⚡ Architecture</h3>
    <h2>MobileNetV2</h2>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="glass-card">
    <h3>📸 Input Size</h3>
    <h2>224×224</h2>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown("""
    <div class="glass-card">
    <h3>🚀 Prediction</h3>
    <h2>Real-Time</h2>
    </div>
    """, unsafe_allow_html=True)

# ======================================================
# HISTORY SECTION
# ======================================================

st.write("")
st.write("")

st.subheader("📈 Recent Inspection History")

if os.path.exists("history.csv"):

    history = pd.read_csv("history.csv")

    st.dataframe(
        history.tail(10),
        use_container_width=True
    )

# ======================================================
# ABOUT SECTION
# ======================================================

st.write("")
st.write("")

st.subheader("📘 About This Project")

st.write("""

### AI Vehicle Damage Assessment System

This project uses Convolutional Neural Networks (CNN)
and MobileNetV2 Transfer Learning to automatically
detect vehicle damage from uploaded images.

### 🚀 Features

✅ Deep Learning Image Classification

✅ Vehicle Damage Detection

✅ Real-Time AI Prediction

✅ Confidence Score Analysis

✅ Inspection Summary Generation

✅ Prediction History Tracking

✅ Modern Streamlit Dashboard

### 🎯 Applications

- Vehicle Inspection
- Insurance Assessment
- Automobile Service Centers
- Fleet Monitoring

""")

# ======================================================
# FOOTER
# ======================================================

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:#cbd5e1;'>

🚘 AI Vehicle Damage Assessment System

Built using TensorFlow • MobileNetV2 • CNN • Streamlit • Computer Vision

</div>
""",
unsafe_allow_html=True
)