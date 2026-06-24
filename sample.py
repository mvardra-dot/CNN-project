
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Vehicle Damage Detection",
    page_icon="🚗",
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

/* GLOBAL TEXT */
h1,h2,h3,h4,h5,h6,p,label{
    color:white;
}

/* MAIN CONTAINER */
.block-container{
    padding-top:2rem;
    max-width:1400px;
}

/* SIDEBAR */
[data-testid="stSidebar"]{
    background-color: rgba(15, 23, 42, 0.7);
    backdrop-filter: blur(10px);
}

/* =========================
   🌟 GLASS CARD BASE STYLE
========================= */

.glass-card{
    background: rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 25px;
    text-align: center;

    border: 1px solid rgba(255,255,255,0.15);
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);

    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);

    transition: 0.3s ease;
}

.glass-card:hover{
    transform: translateY(-6px);
    box-shadow: 0 12px 45px rgba(0,0,0,0.4);
}

/* RESULT CARDS */
.result-good{
    background: rgba(5,46,22,0.35);
    border-radius: 20px;
    padding: 30px;
    text-align:center;

    border: 1px solid rgba(34,197,94,0.6);
    backdrop-filter: blur(12px);
}

.result-bad{
    background: rgba(69,10,10,0.35);
    border-radius: 20px;
    padding: 30px;
    text-align:center;

    border: 1px solid rgba(239,68,68,0.6);
    backdrop-filter: blur(12px);
}

/* PROGRESS BAR spacing */
.stProgress > div > div > div {
    background-color: #38bdf8;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# TITLE
# ======================================================

st.title("🚘 AI Vehicle Damage Detection")

st.markdown("""
Deep Learning based vehicle inspection system using CNN
""")

st.write("")

# ======================================================
# LAYOUT
# ======================================================

left,right = st.columns(2)

# ======================================================
# LEFT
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
# RIGHT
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

        if confidence > 0.5:

            final_confidence = confidence

            st.markdown(f"""
            <div class="result-good">

            <h1>✅ Whole Vehicle</h1>

            <h3>No visible damage detected</h3>

            </div>
            """, unsafe_allow_html=True)

        else:

            final_confidence = 1 - confidence

            st.markdown(f"""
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

    else:

        st.info(
            "Upload an image to start AI prediction."
        )

# ======================================================
# METRICS
# ======================================================

st.write("")
st.write("")

m1,m2,m3,m4 = st.columns(4)

with m1:
    st.markdown("""
    <div class="glass-card">
        <h3>🧠 Model</h3>
        <h2>CNN</h2>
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
        <h3>📸 Image Size</h3>
        <h2>224×224</h2>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown("""
    <div class="glass-card">
        <h3>🚀 Classes</h3>
        <h2>2</h2>
    </div>
    """, unsafe_allow_html=True)

# ======================================================
# ABOUT
# ======================================================

st.write("")
st.write("")

st.subheader("📘 About This Project")

st.write("""
This AI system uses Convolutional Neural Networks (CNN)
and Transfer Learning to detect vehicle damage from images.
         
It automatically analyzes uploaded images and classifies different types of vehicle damage with high accuracy.         

🚀 key Features:
- Deep Learning-based image classification
- CNN + Transfer Learning model
- Computer Vision for damage detection
- Real-time prediction from uploaded images
- Streamlit web application for easy use
         
🎯 Purpose :

To automate vehicle damage detection and support faster decision-making in insurance and inspection processes.
                           
""")
