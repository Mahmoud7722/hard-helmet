import os
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Page Configuration
st.set_page_config(
    page_title="Hard Hat Detection - YOLOv8 Evaluation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paths Configuration
ASSETS_DIR = "assets"
MODEL_PATH = os.path.join("weights", "best.pt")

# Class Mapping (Dataset labels: Mu = Hard Hat, KoMu = No Hard Hat)
CLASS_METRICS = pd.DataFrame(
    {
        "Class": ["All", "Mu (Hard Hat)", "KoMu (No Hard Hat)"],
        "Images": [1622, 1493, 292],
        "Instances": [5946, 4486, 1460],
        "Precision": [0.938, 0.951, 0.925],
        "Recall": [0.936, 0.946, 0.926],
        "mAP@0.5": [0.961, 0.972, 0.950],
        "mAP@0.5:0.95": [0.644, 0.648, 0.640],
    }
)


@st.cache_resource
def load_model(path: str):
    if os.path.exists(path):
        return YOLO(path)
    return None


def display_image(filename: str, caption: str):
    filepath = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(filepath):
        st.image(filepath, caption=caption, use_container_width=True)
    else:
        st.warning(f"File not found: {filepath}")


# Sidebar
st.sidebar.title("Model Configuration")
st.sidebar.markdown(
    """
    **Architecture:** YOLOv8n  
    **Parameters:** 3.13M  
    **Input Size:** 640x640  
    **Epochs:** 100  
    **Batch Size:** 16  
    **Dataset:** Hard-Hat (Roboflow)  
    **Train / Val Split:** 3,785 / 1,622 images  
    """
)
st.sidebar.divider()
conf_threshold = st.sidebar.slider(
    "Inference Confidence Threshold", min_value=0.10, max_value=0.95, value=0.40, step=0.05
)

# Header
st.title("Hard Hat Detection - YOLOv8n Dashboard")
st.markdown(
    "Model evaluation, training diagnostics, validation comparisons, and live inference."
)
st.divider()

# Top-Level KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("mAP@0.5", "0.961")
col2.metric("mAP@0.5:0.95", "0.644")
col3.metric("Precision", "0.938")
col4.metric("Recall", "0.936")

# Main Navigation Tabs (Live Inference is first -> default tab)
tab_inference, tab_overview, tab_curves, tab_validation = st.tabs(
    [
        "Live Inference",
        "Training Overview",
        "Evaluation Curves",
        "Validation Predictions",
    ]
)

# --- TAB 1: LIVE INFERENCE (DEFAULT) ---
with tab_inference:
    st.subheader("Test Model on New Images")
    model = load_model(MODEL_PATH)

    if model is None:
        st.error(
            f"Model weights not found at `{MODEL_PATH}`. Place `best.pt` inside the `weights/` directory to enable live inference."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            results = model.predict(image, conf=conf_threshold)
            annotated_bgr = results[0].plot()
            annotated_rgb = annotated_bgr[:, :, ::-1]

            inf_col1, inf_col2 = st.columns(2)
            with inf_col1:
                st.image(image, caption="Original Image", use_container_width=True)
            with inf_col2:
                st.image(
                    annotated_rgb,
                    caption=f"Predictions (Confidence >= {conf_threshold:.2f})",
                    use_container_width=True,
                )

            boxes = results[0].boxes
            if len(boxes) > 0:
                names = model.names
                counts = {}
                for cls_id in boxes.cls.tolist():
                    label = names[int(cls_id)]
                    counts[label] = counts.get(label, 0) + 1
                summary_df = pd.DataFrame(
                    list(counts.items()), columns=["Detected Class", "Count"]
                )
                st.subheader("Detection Summary")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            else:
                st.info("No objects detected at the current confidence threshold.")

# --- TAB 2: TRAINING OVERVIEW ---
with tab_overview:
    st.subheader("Validation Summary by Class")
    st.dataframe(CLASS_METRICS, use_container_width=True, hide_index=True)

    st.subheader("Training and Validation Losses / Metrics")
    display_image("results.png", "Loss and Metric Progression Across 100 Epochs")

    st.subheader("Dataset Label Distribution")
    display_image("labels.jpg", "Class Distribution and Bounding Box Geometry")

# --- TAB 3: EVALUATION CURVES ---
with tab_curves:
    st.subheader("Confusion Matrices")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        display_image("confusion_matrix_normalized.png", "Normalized Confusion Matrix")
    with cm_col2:
        display_image("confusion_matrix.png", "Raw Confusion Matrix")

    st.divider()
    st.subheader("Confidence and Precision-Recall Curves")
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        display_image("BoxPR_curve.png", "Precision-Recall Curve")
        display_image("BoxP_curve.png", "Precision-Confidence Curve")
    with c_col2:
        display_image("BoxF1_curve.png", "F1-Confidence Curve")
        display_image("BoxR_curve.png", "Recall-Confidence Curve")

# --- TAB 4: VALIDATION PREDICTIONS ---
with tab_validation:
    st.subheader("Ground Truth vs. Model Predictions")
    batch_option = st.selectbox("Select Validation Batch", ["Batch 0", "Batch 1", "Batch 2"])
    batch_idx = batch_option.split()[-1]

    v_col1, v_col2 = st.columns(2)
    with v_col1:
        display_image(
            f"val_batch{batch_idx}_labels.jpg",
            f"Validation Batch {batch_idx} - Ground Truth Labels",
        )
    with v_col2:
        display_image(
            f"val_batch{batch_idx}_pred.jpg",
            f"Validation Batch {batch_idx} - Model Predictions",
        )