
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Aerial Object Classification System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. APPLICATION STYLING
# ============================================================

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #2563EB;
        text-align: center;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        color: #64748b;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        background-color: rgba(100, 116, 139, 0.10);
        text-align: center;
        margin: 10px 0;
    }

    .result-label {
        font-size: 25px;
        font-weight: bold;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        padding: 20px;
        font-size: 13px;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Custom CNN": (
        BASE_DIR / "models" / "best_custom_cnn_compatible.keras"
    ),
    "MobileNetV2": (
        BASE_DIR / "models" / "best_mobilenetv2_compatible.keras"
    ),
    "ResNet50": (
        BASE_DIR / "models" / "best_resnet50_compatible.keras"
    )
}

CLASS_NAMES = ["Bird", "Drone"]

IMG_SIZE = (224, 224)

PRIMARY_MODEL = "ResNet50"


# ============================================================
# 4. REGISTER CUSTOM RESNET50 PREPROCESSING LAYER
# ============================================================

@tf.keras.utils.register_keras_serializable(package="Custom")
class ResNetPreprocessing(tf.keras.layers.Layer):

    def call(self, inputs):

        return tf.keras.applications.resnet50.preprocess_input(
            inputs * 255.0
        )


# ============================================================
# 5. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():

    models = {}
    errors = {}

    custom_objects = {
        "ResNetPreprocessing": ResNetPreprocessing,
        "Custom>ResNetPreprocessing": ResNetPreprocessing
    }

    for model_name, model_path in MODEL_PATHS.items():

        try:

            if not model_path.exists():

                errors[model_name] = (
                    f"Model file not found: {model_path}"
                )

                continue

            model = tf.keras.models.load_model(
                str(model_path),
                custom_objects=custom_objects,
                compile=False,
                safe_mode=True
            )

            models[model_name] = model

        except Exception as error:

            errors[model_name] = str(error)

    return models, errors


# ============================================================
# 6. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Normalize image pixels to [0, 1]
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 7. MODEL PREDICTION
# ============================================================

def predict_image(model, image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    prediction = np.asarray(prediction).reshape(-1)

    if prediction.size != 1:

        raise ValueError(
            "Expected a binary sigmoid model with one output."
        )

    score = float(prediction[0])

    if not np.isfinite(score) or not 0 <= score <= 1:

        raise ValueError(
            "Model output is not a valid sigmoid probability."
        )

    # Assumed binary output convention:
    # 0 = Bird
    # 1 = Drone
    #
    # Verify this mapping against the original training pipeline.

    if score >= 0.5:

        predicted_class = "Drone"
        confidence = score * 100

    else:

        predicted_class = "Bird"
        confidence = (1 - score) * 100

    return predicted_class, confidence


# ============================================================
# 8. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🛰️ Aerial Object Classification System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Deep Learning Based Bird and Drone Classification'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 9. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🛰️ Aerial AI")

st.sidebar.markdown(
    "Intelligent Aerial Image Classification"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Classification",
        "Model Comparison",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Available Models")

st.sidebar.write("🧠 Custom CNN")
st.sidebar.write("📱 MobileNetV2")
st.sidebar.write("🏆 ResNet50")

st.sidebar.divider()

st.sidebar.caption(
    "Project: Aerial Object Classification"
)


# ============================================================
# 10. HOME PAGE
# ============================================================

if page == "Home":

    st.header("Welcome to Aerial AI")

    st.write(
        "This application uses deep learning to classify "
        "aerial images into two categories: Bird and Drone."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Classification Classes",
            "2"
        )

    with col2:

        st.metric(
            "Deep Learning Models",
            "3"
        )

    with col3:

        st.metric(
            "Primary Model",
            "ResNet50"
        )

    st.divider()

    st.subheader("Application Features")

    feature1, feature2 = st.columns(2)

    with feature1:

        st.markdown("""
        **📤 Image Upload**

        - Upload JPG, JPEG and PNG images
        - Preview uploaded images
        - Analyze aerial images
        """)

    with feature2:

        st.markdown("""
        **📷 Live Camera Capture**

        - Capture images using your webcam
        - Preview captured images
        - Perform classification immediately
        """)

    st.info(
        "Navigate to Image Classification to start analyzing images."
    )


# ============================================================
# 11. IMAGE CLASSIFICATION PAGE
# ============================================================

elif page == "Image Classification":

    st.header("Image Classification")

    st.write(
        "Choose an image using file upload or your live camera."
    )

    input_method = st.radio(
        "Select Image Input Method",
        [
            "Upload Image",
            "Live Camera Capture"
        ],
        horizontal=True
    )

    image = None

    # --------------------------------------------------------
    # IMAGE UPLOAD
    # --------------------------------------------------------

    if input_method == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload an aerial image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG and PNG"
        )

        if uploaded_file is not None:

            try:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

            except Exception as error:

                st.error(
                    f"Unable to read uploaded image: {error}"
                )

    # --------------------------------------------------------
    # LIVE CAMERA CAPTURE
    # --------------------------------------------------------

    elif input_method == "Live Camera Capture":

        camera_image = st.camera_input(
            "Capture an image using your webcam"
        )

        if camera_image is not None:

            try:

                image = Image.open(
                    camera_image
                ).convert("RGB")

            except Exception as error:

                st.error(
                    f"Unable to read camera image: {error}"
                )

    # --------------------------------------------------------
    # IMAGE PREVIEW
    # --------------------------------------------------------

    if image is not None:

        st.divider()

        col1, col2 = st.columns([1.2, 1])

        with col1:

            st.subheader("Image Preview")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Image Information")

            st.write(
                f"Width: {image.width} pixels"
            )

            st.write(
                f"Height: {image.height} pixels"
            )

            st.write(
                f"Image format: {image.format or 'RGB'}"
            )

            st.write(
                f"Image size: {image.width} × {image.height}"
            )

        st.divider()

        # ----------------------------------------------------
        # ANALYZE IMAGE BUTTON
        # ----------------------------------------------------

        if st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Loading trained models..."):

                models, errors = load_models()

            if not models:

                st.error(
                    "No models could be loaded. "
                    "Please check your models directory."
                )

                for model_name, error in errors.items():

                    st.error(
                        f"{model_name}: {error}"
                    )

            else:

                try:

                    image_array = preprocess_image(image)

                    results = []

                    progress = st.progress(0)

                    status = st.empty()

                    total_models = len(models)

                    for index, (model_name, model) in enumerate(
                        models.items()
                    ):

                        status.write(
                            f"Analyzing with {model_name}..."
                        )

                        label, confidence = predict_image(
                            model,
                            image_array
                        )

                        results.append({
                            "Model": model_name,
                            "Prediction": label,
                            "Confidence (%)": round(
                                confidence, 2
                            )
                        })

                        progress.progress(
                            (index + 1) / total_models
                        )

                    status.success(
                        "All available models completed analysis."
                    )

                    results_df = pd.DataFrame(results)

                    st.success(
                        "Image classification completed!"
                    )

                    # ----------------------------------------
                    # RESULTS TABLE
                    # ----------------------------------------

                    st.subheader("Model Prediction Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ----------------------------------------
                    # CONFIDENCE SCORES
                    # ----------------------------------------

                    st.subheader("Prediction Confidence")

                    for _, row in results_df.iterrows():

                        st.write(
                            f"**{row['Model']} — "
                            f"{row['Prediction']}**"
                        )

                        st.progress(
                            int(row["Confidence (%)"])
                        )

                        st.caption(
                            f"{row['Confidence (%)']}% model confidence"
                        )

                    # ----------------------------------------
                    # PRIMARY MODEL RESULT
                    # ----------------------------------------

                    st.divider()

                    st.subheader(
                        "Primary Model Result — ResNet50"
                    )

                    resnet_result = results_df[
                        results_df["Model"] == PRIMARY_MODEL
                    ]

                    if not resnet_result.empty:

                        final_label = (
                            resnet_result.iloc[0]["Prediction"]
                        )

                        final_confidence = (
                            resnet_result.iloc[0]["Confidence (%)"]
                        )

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <div>Final Classification</div>
                                <div class="result-label">
                                    {final_label}
                                </div>
                                <div>
                                    Confidence: {final_confidence}%
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        st.warning(
                            "ResNet50 is unavailable. "
                            "No primary-model result can be displayed."
                        )

                    # ----------------------------------------
                    # MODEL LOADING ISSUES
                    # ----------------------------------------

                    if errors:

                        with st.expander(
                            "Model loading issues"
                        ):

                            for name, error in errors.items():

                                st.write(
                                    f"**{name}:** {error}"
                                )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ============================================================
# 12. MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    st.write(
        "Comparison of the three trained classification models "
        "using their recorded test-set evaluation results."
    )

    comparison_data = {

        "Model": [
            "Custom CNN",
            "MobileNetV2",
            "ResNet50"
        ],

        "Accuracy (%)": [
            82.79,
            97.67,
            99.53
        ],

        "Precision (%)": [
            82.81,
            97.68,
            99.54
        ],

        "Recall (%)": [
            82.79,
            97.67,
            99.53
        ],

        "F1 Score (%)": [
            82.80,
            97.68,
            99.54
        ],

        "Test Loss": [
            0.3535,
            0.0550,
            0.0192
        ]
    }

    comparison_df = pd.DataFrame(
        comparison_data
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Accuracy Comparison")

    chart_data = comparison_df.set_index(
        "Model"
    )["Accuracy (%)"]

    st.bar_chart(chart_data)

    st.subheader("F1 Score Comparison")

    f1_chart_data = comparison_df.set_index(
        "Model"
    )["F1 Score (%)"]

    st.bar_chart(f1_chart_data)

    st.info(
        "ResNet50 achieved the highest recorded test accuracy "
        "of 99.53% on the 215-image test set."
    )

    st.caption(
        "These metrics represent the recorded test-set results "
        "and do not guarantee performance on unseen real-world images."
    )


# ============================================================
# 13. ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    st.header("About the Project")

    st.write("""
    Aerial Object Classification is a deep learning project
    designed to distinguish between birds and drones in aerial images.

    The project compares three deep learning architectures.
    """)

    st.subheader("1. Custom CNN")

    st.write(
        "A custom Convolutional Neural Network trained "
        "for binary image classification."
    )

    st.subheader("2. MobileNetV2")

    st.write(
        "A lightweight pretrained convolutional architecture "
        "used for efficient image classification."
    )

    st.subheader("3. ResNet50")

    st.write(
        "A pretrained residual network selected as the "
        "primary classification model."
    )

    st.subheader("Project Classification Categories")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🐦 Bird")

    with col2:

        st.markdown("### 🚁 Drone")

    st.divider()

    st.subheader("Project Technologies")

    st.markdown("""
    - Python
    - TensorFlow / Keras
    - Streamlit
    - NumPy
    - Pandas
    - Pillow
    - Deep Learning
    - Transfer Learning
    """)

    st.subheader("Model Evaluation")

    st.write("""
    The three models were evaluated using a held-out test dataset.
    Accuracy, precision, recall, F1 score and test loss were used
    to compare their classification performance.
    """)


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Aerial Object Classification System<br>
        Powered by Custom CNN, MobileNetV2 and ResNet50<br>
        Deep Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
