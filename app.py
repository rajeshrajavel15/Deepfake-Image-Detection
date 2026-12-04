import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Deepfake Image Detection",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "mobilenet_best_20k.keras"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #101827, #172554);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: 800;
    color: #A78BFA;
}

.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 16px;
    margin-bottom: 25px;
}

.info-card {
    background: #1E293B;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #475569;
    margin-bottom: 15px;
}

.result-card {
    background: #263449;
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #64748B;
}

div.stButton > button {
    background-color: #7C3AED;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #6D28D9;
    color: white;
}

.footer {
    text-align: center;
    color: #CBD5E1;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_detection_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, model):

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Check for preprocessing inside the model
    has_rescaling = any(
        isinstance(layer, tf.keras.layers.Rescaling)
        for layer in model.layers
    )

    if not has_rescaling:
        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'DEEPFAKE IMAGE DETECTION'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered image authenticity analysis '
    'using deep learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. NAVIGATION
# ==========================================

page = st.radio(
    "Navigation",
    [
        "Home",
        "About Project",
        "How It Works"
    ],
    horizontal=True
)

st.divider()


# ==========================================
# 7. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("## Image Detection Dashboard")

    st.write(
        "Upload a facial image to analyse whether "
        "it is REAL or FAKE."
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            label="Choose an image",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        if uploaded_file is not None:

            try:
                image = Image.open(uploaded_file).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded Image",
                    use_container_width=True
                )

                st.caption(
                    f"Image dimensions: {image.width} × {image.height}"
                )

            except Exception:
                image = None
                st.error("Unable to read the uploaded image.")

        else:
            image = None