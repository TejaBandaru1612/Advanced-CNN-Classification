import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time

from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CNN Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv(
    "API_URL",
    "https://advanced-cnn-classification.onrender.com/predict"
)

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #111111;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #080808;
    border-right: 1px solid #292929;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.metric-card {
    background-color: #080808;
    border: 1px solid #242424;
    border-radius: 12px;
    padding: 20px;
    min-height: 125px;
}

.metric-title {
    color: #999999;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: 700;
    margin-top: 8px;
}

.metric-subtitle {
    color: #62DDB0;
    font-size: 12px;
    margin-top: 5px;
}

.section-title {
    color: #ffffff;
    font-size: 21px;
    font-weight: 600;
}

.result-card {
    background-color: #080808;
    border: 1px solid #292929;
    border-radius: 12px;
    padding: 22px;
    margin-bottom: 15px;
}

.status-badge {
    background-color: #123C2E;
    color: #62DDB0;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
}

div.stButton > button {
    background-color: #62DDB0;
    color: #080808;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    width: 100%;
    height: 45px;
}

div.stButton > button:hover {
    background-color: #45C99B;
    color: #000000;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🧠 CNN Studio")

    st.caption("Advanced Image Classification")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Models",
            "Datasets",
            "Model Evaluation",
            "Documentation"
        ]
    )

    st.divider()

    st.markdown("### Model Information")

    st.markdown("**Advanced CNN Classifier**")

    st.markdown(
        '<span class="status-badge">● Model Ready</span>',
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("CNN Classification System")

    st.caption("Version 1.0.0")


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown(
        "# Advanced CNN Classifier"
    )

    st.markdown(
        "Monitor your model and classify natural scene images."
    )

    st.markdown(
        '<span class="status-badge">● Ready</span>',
        unsafe_allow_html=True
    )

    st.write("")

    # ======================================
    # METRIC CARDS
    # ======================================

    col1, col2, col3, col4, col5 = st.columns(5)

    metrics = [
        ("Test Accuracy", "64.77%", "Baseline Model V1"),
        ("Test Loss", "See Report", "Evaluation metric"),
        ("Inference Speed", "Live", "Measured per request"),
        ("Classes", "06", "Six scene categories"),
        ("Dataset Images", "17,034", "Training + testing")
    ]

    for col, metric in zip(
        [col1, col2, col3, col4, col5],
        metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{metric[0]}</div>
                <div class="metric-value">{metric[1]}</div>
                <div class="metric-subtitle">{metric[2]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    # ======================================
    # PREDICTION WORKSPACE
    # ======================================

    st.markdown(
        '<div class="section-title">Try Model</div>',
        unsafe_allow_html=True
    )

    st.write("")

    left, right = st.columns([3, 1])

    with left:

        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            "Upload a natural scene image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded_file:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

            predict_button = st.button(
                "⚡ Analyze Image",
                use_container_width=True
            )

            if predict_button:

                with st.spinner("CNN model is analyzing your image..."):

                    try:

                        uploaded_file.seek(0)

                        files = {
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type
                            )
                        }

                        start_time = time.perf_counter()

                        response = requests.post(
                            API_URL,
                            files=files,
                            timeout=120
                        )

                        response.raise_for_status()

                        elapsed = (
                            time.perf_counter() - start_time
                        ) * 1000

                        result = response.json()

                        st.session_state["prediction"] = result

                        st.session_state["latency"] = elapsed

                    except requests.exceptions.RequestException as error:

                        st.error(
                            f"Backend connection failed: {error}"
                        )

                    except Exception as error:

                        st.error(
                            f"Prediction failed: {error}"
                        )

        else:

            st.info(
                "Upload an image to start classification."
            )

    # ======================================
    # PREDICTION RESULTS
    # ======================================

    with right:

        st.markdown("### Prediction Results")

        if "prediction" in st.session_state:

            result = st.session_state["prediction"]

            predicted_class = result["predicted_class"]

            confidence = result["confidence"]

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.caption("PREDICTED CLASS")

            st.markdown(
                f"## {predicted_class.upper()}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("### Class Probabilities")

            # ======================================
            # IMPROVED PROBABILITY CHART
            # ======================================

            probabilities = result["probabilities"]

            df = pd.DataFrame({
                "Class": list(probabilities.keys()),
                "Probability": list(probabilities.values())
            })

            df = df.sort_values(
                by="Probability",
                ascending=True
            )

            fig = px.bar(
                df,
                x="Probability",
                y="Class",
                orientation="h",
                hover_data={
                    "Probability": ":.2f"
                }
            )

            fig.update_traces(
                marker_color="#62DDB0",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Probability: %{x:.2f}%"
                    "<extra></extra>"
                )
            )

            fig.update_layout(
                height=330,
                paper_bgcolor="#080808",
                plot_bgcolor="#080808",
                font_color="white",
                xaxis_title="Probability (%)",
                yaxis_title="",
                xaxis=dict(
                    range=[0, 105],
                    showgrid=True,
                    gridcolor="#292929"
                ),
                yaxis=dict(
                    automargin=True
                ),
                margin=dict(
                    l=15,
                    r=20,
                    t=15,
                    b=35
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Display exact probabilities

            st.markdown("#### Probability Details")

            display_df = df.sort_values(
                by="Probability",
                ascending=False
            ).copy()

            display_df["Probability"] = (
                display_df["Probability"].map(
                    lambda value: f"{value:.2f}%"
                )
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"CNN Inference Time: "
                f"{result['inference_time_ms']:.2f} ms"
            )

            st.caption(
                f"Total API Response Time: "
                f"{st.session_state['latency']:.2f} ms"
            )

            st.warning(
                "Model predictions are estimates and may be incorrect."
            )

        else:

            st.markdown(
                '<div class="result-card">'
                '<h3>Waiting for image</h3>'
                '<p style="color:#999999;">'
                'Upload an image and click Analyze Image '
                'to see classification results.'
                '</p></div>',
                unsafe_allow_html=True
            )


# ==========================================
# MODELS PAGE
# ==========================================

elif page == "Models":

    st.title("Model Management")

    st.markdown("### Advanced CNN Classifier V1")

    st.success("Model Status: Ready")

    st.write("Architecture: Custom CNN")

    st.write("Input Shape: 128 × 128 × 3")

    st.write("Output Classes: 6")

    st.write("Total Parameters: 423,526")

    st.write("Training Epochs: 5")

    st.write("Optimizer: Adam")

    st.write("Loss Function: Sparse Categorical Crossentropy")


# ==========================================
# DATASETS PAGE
# ==========================================

elif page == "Datasets":

    st.title("Dataset Information")

    st.write("Intel Image Classification Dataset")

    dataset_data = pd.DataFrame({

        "Class": CLASSES,

        "Training Images": [
            2191, 2271, 2404,
            2512, 2274, 2382
        ],

        "Testing Images": [
            437, 474, 553,
            525, 510, 501
        ]

    })

    dataset_data["Total Images"] = (
        dataset_data["Training Images"]
        + dataset_data["Testing Images"]
    )

    st.dataframe(
        dataset_data,
        use_container_width=True,
        hide_index=True
    )

    st.metric("Total Training Images", "14,034")

    st.metric("Total Testing Images", "3,000")

    st.metric("Total Labeled Images", "17,034")


# ==========================================
# MODEL EVALUATION PAGE
# ==========================================

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    st.markdown("### CNN Model V1")

    st.metric("Test Accuracy", "64.77%")

    evaluation_data = pd.DataFrame({

        "Class": CLASSES,

        "Precision": [
            0.48, 0.96, 0.92,
            0.83, 0.50, 0.79
        ],

        "Recall": [
            0.90, 0.90, 0.04,
            0.54, 0.90, 0.72
        ],

        "F1 Score": [
            0.62, 0.93, 0.08,
            0.65, 0.64, 0.75
        ]

    })

    st.dataframe(
        evaluation_data,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Glacier classification requires improvement."
    )


# ==========================================
# DOCUMENTATION PAGE
# ==========================================

elif page == "Documentation":

    st.title("Documentation")

    st.markdown("""
    ### Advanced CNN Image Classification

    **Project Objective**

    Classify natural scene images into six categories.

    **CNN Architecture**

    - Input Layer
    - Image Rescaling
    - Data Augmentation
    - Four Convolutional Blocks
    - Batch Normalization
    - Max Pooling
    - Global Average Pooling
    - Dense Layer
    - Dropout
    - Softmax Output

    **Technology Stack**

    - Python
    - TensorFlow
    - Keras
    - FastAPI
    - Streamlit
    - Plotly

    **Dataset Classes**

    1. Buildings
    2. Forest
    3. Glacier
    4. Mountain
    5. Sea
    6. Street
    """)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Advanced CNN Classification | "
    "Powered by TensorFlow, FastAPI and Streamlit"
)


