"""
Streamlit Web Application (Phase 6)
-----------------------------------
Interactive web interface for Automated Plant Disease Detection using the
trained MobileNetV2 baseline model (models/plant_disease_mobilenetv2_160_baseline.keras).

Features:
- Accepts JPG, JPEG, and PNG leaf image uploads with graceful error handling.
- Caches the trained model and class mapping once per server session
  (@st.cache_resource) for low memory usage on CPU-only systems.
- Preprocesses uploaded images identically to training:
    RGB -> resize to model's actual input size (160x160) ->
    MobileNetV2 preprocess_input ONCE (no extra 0-1 normalization).
- Displays the top predicted disease, confidence percentage, and top-3 rankings.
- Generates a Grad-CAM heatmap overlay reusing src/evaluate_model.py helpers.
- Shows a brief informational recommendation per class with a clear disclaimer
  (not professional agricultural advice).
- Never modifies the saved model and never touches the test dataset.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Project paths (all resolved relative to PROJECT_ROOT)
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "plant_disease_mobilenetv2_160_baseline.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

DEFAULT_IMG_SIZE: Tuple[int, int] = (160, 160)
MAX_TOP_K: int = 3

# ---------------------------------------------------------------------------
# General informational notes for all 15 PlantVillage classes
# (Strictly informational — NOT professional agricultural advice.)
# ---------------------------------------------------------------------------
DISEASE_RECOMMENDATIONS: Dict[str, str] = {
    "Pepper__bell___Bacterial_spot": (
        "Often linked to warm, wet conditions. Common preventive practices include "
        "removing severely affected leaves, avoiding overhead watering, spacing plants "
        "for airflow, and rotating crops away from peppers and tomatoes."
    ),
    "Pepper__bell___healthy": (
        "This leaf appears healthy based on the model's visual patterns. Continue "
        "monitoring foliage regularly, watering at the base, and keeping good soil "
        "drainage and airflow."
    ),
    "Potato___Early_blight": (
        "Associated with dark, concentric spot patterns on older leaves. General care "
        "includes removing lower infected debris, avoiding wet foliage overnight, "
        "mulching soil, and rotating crops each season."
    ),
    "Potato___healthy": (
        "This leaf appears healthy based on the model's visual patterns. Maintain "
        "balanced watering, good spacing, and routine leaf inspections for early spots "
        "or pests."
    ),
    "Potato___Late_blight": (
        "Can spread quickly in cool, humid weather. General guidance is to isolate or "
        "remove affected plant material promptly, avoid overhead irrigation, and seek "
        "local guidance if widespread lesions appear."
    ),
    "Tomato__Target_Spot": (
        "Characterized by small brown lesions that can expand on leaves. Common "
        "management steps include pruning lower leaves, improving air circulation, "
        "watering the soil rather than leaves, and clearing plant debris."
    ),
    "Tomato__Tomato_mosaic_virus": (
        "A viral condition commonly spread through handling and contaminated tools. "
        "Sanitize hands and pruning tools frequently, avoid tobacco contact near "
        "plants, and remove heavily affected plants to limit spread."
    ),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "Typically associated with whitefly transmission. General preventive practices "
        "include inspecting leaf undersides for insects, using fine insect netting where "
        "practical, controlling nearby weeds, and removing severely stunted plants."
    ),
    "Tomato_Bacterial_spot": (
        "Often encouraged by splashing water and humid conditions. Water at the base "
        "of the plant, avoid working with wet foliage, remove heavily spotted leaves, "
        "and practice crop rotation."
    ),
    "Tomato_Early_blight": (
        "Usually begins on older, lower leaves with dark ringed spots. Mulch around "
        "the base, stake plants to keep leaves off the soil, prune lower foliage for "
        "airflow, and clean up plant debris after harvest."
    ),
    "Tomato_healthy": (
        "This leaf appears healthy based on the model's visual patterns. Continue "
        "consistent base watering, adequate sunlight, and periodic checks on both "
        "upper and lower leaf surfaces."
    ),
    "Tomato_Late_blight": (
        "Thrives in cool, damp weather and can progress rapidly. Remove severely "
        "affected leaves, keep foliage dry, avoid crowding plants, and monitor "
        "neighboring tomato or potato plants closely."
    ),
    "Tomato_Leaf_Mold": (
        "Common in humid, poorly ventilated spaces such as greenhouses. Improve "
        "ventilation, reduce leaf wetness, space plants properly, and remove older "
        "affected leaves to slow further spread."
    ),
    "Tomato_Septoria_leaf_spot": (
        "Often appears as numerous small spots with lighter centers on lower leaves. "
        "Avoid splashing soil onto leaves, mulch the bed, remove heavily affected "
        "lower leaves, and clear debris at season end."
    ),
    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "Associated with fine speckling and webbing in warm, dry conditions. Check "
        "leaf undersides closely, gently rinse dusty foliage with water, keep plants "
        "well-hydrated, and monitor for spread to nearby leaves."
    ),
}

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon=":material/eco:",
    layout="wide",
)


def format_class_label(raw_name: str) -> str:
    """Turn a raw PlantVillage folder name into a readable display label."""
    parts = [part.strip() for part in raw_name.replace("___", " — ").replace("__", " ").split(" — ")]
    cleaned = []
    for part in parts:
        text = part.replace("_", " ").strip()
        cleaned.append(text.title() if text.islower() else text)
    return " — ".join(cleaned)


def get_model_input_size(
    model,
    fallback_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> Tuple[int, int]:
    """Read (height, width) dynamically from a loaded Keras model."""
    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, list) and input_shape:
        input_shape = input_shape[0]
    if (
        isinstance(input_shape, tuple)
        and len(input_shape) >= 3
        and isinstance(input_shape[1], int)
        and isinstance(input_shape[2], int)
    ):
        return (input_shape[1], input_shape[2])
    return fallback_size


@st.cache_resource(show_spinner="Loading MobileNetV2 model...")
def load_model_bundle(
    model_path_str: str,
    class_names_path_str: str,
) -> Tuple[Optional[object], List[str], Tuple[int, int], Optional[object], Optional[str]]:
    """Load the saved Keras model and ordered class labels once per session.

    Returns:
        (model, class_names, input_size, gradcam_components, error_message)
    """
    model_path = Path(model_path_str)
    class_names_path = Path(class_names_path_str)

    if not model_path.exists():
        return (
            None,
            [],
            DEFAULT_IMG_SIZE,
            None,
            f"Model file not found at `models/{model_path.name}`. Complete Phase 4 training first.",
        )

    if not class_names_path.exists():
        return (
            None,
            [],
            DEFAULT_IMG_SIZE,
            None,
            f"Class names file not found at `models/{class_names_path.name}`. Run Phase 3 preprocessing first.",
        )

    try:
        with class_names_path.open("r", encoding="utf-8") as file:
            class_names = json.load(file)
        if not isinstance(class_names, list) or not all(isinstance(c, str) for c in class_names):
            return None, [], DEFAULT_IMG_SIZE, None, "Invalid format in `models/class_names.json`."
        if len(class_names) == 0:
            return None, [], DEFAULT_IMG_SIZE, None, "`models/class_names.json` is empty."
    except (json.JSONDecodeError, OSError) as exc:
        return None, [], DEFAULT_IMG_SIZE, None, f"Could not read `models/class_names.json`: {exc}"

    try:
        import tensorflow as tf
        from src.evaluate_model import _extract_gradcam_components

        # compile=False loads read-only with lower memory usage for CPU inference
        model = tf.keras.models.load_model(model_path, compile=False)
        model_output_classes = int(model.output_shape[-1])
        if model_output_classes != len(class_names):
            return (
                None,
                [],
                DEFAULT_IMG_SIZE,
                None,
                (
                    f"Model output dimension ({model_output_classes}) does not match "
                    f"class_names.json count ({len(class_names)})."
                ),
            )

        input_size = get_model_input_size(model)
        gradcam_components = _extract_gradcam_components(model)
        return model, class_names, input_size, gradcam_components, None
    except Exception as exc:
        return None, [], DEFAULT_IMG_SIZE, None, f"Failed to load model: {exc}"


def preprocess_pil_image(
    image: Image.Image,
    target_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Convert PIL image to RGB, resize to target_size (H, W), and preprocess once.

    Applies MobileNetV2 preprocess_input (scales [0, 255] -> [-1, 1]) with NO
    additional 0-1 normalization.
    """
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    rgb_image = image.convert("RGB")
    # PIL resize expects (width, height)
    resized = rgb_image.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)
    return preprocess_input(batch)


def predict_top_k(
    model,
    preprocessed_batch: np.ndarray,
    class_names: List[str],
    top_k: int = MAX_TOP_K,
) -> Tuple[np.ndarray, List[Dict]]:
    """Run lightweight single-batch inference and return sorted top-k predictions."""
    # Direct call is faster and lighter in memory than model.predict() for 1 image
    probs = np.asarray(model(preprocessed_batch, training=False)).reshape(-1)
    k = min(top_k, len(class_names))
    top_indices = np.argsort(probs)[::-1][:k]

    results = [
        {
            "rank": rank,
            "class_index": int(idx),
            "class_name": class_names[int(idx)],
            "display_name": format_class_label(class_names[int(idx)]),
            "probability": float(probs[int(idx)]),
            "confidence_pct": float(probs[int(idx)]) * 100.0,
        }
        for rank, idx in enumerate(top_indices, start=1)
    ]
    return probs, results


def generate_gradcam_images(
    image: Image.Image,
    preprocessed_batch: np.ndarray,
    class_index: int,
    gradcam_components: Tuple,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Grad-CAM heatmap and blended overlay RGB arrays using evaluate_model helpers."""
    from src.evaluate_model import compute_gradcam_heatmap

    base_model, gap_layer, dropout_layer, dense_layer = gradcam_components
    heatmap = compute_gradcam_heatmap(
        preprocessed_batch=preprocessed_batch,
        class_index=class_index,
        base_model=base_model,
        gap_layer=gap_layer,
        dropout_layer=dropout_layer,
        dense_layer=dense_layer,
    )

    orig_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = orig_rgb.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = cv2.addWeighted(orig_rgb, 0.58, heatmap_rgb, 0.42, 0.0)
    return heatmap_rgb, overlay_rgb


def get_recommendation(class_name: str) -> str:
    """Return a concise informational note for the predicted class."""
    return DISEASE_RECOMMENDATIONS.get(
        class_name,
        "No specific informational note is listed for this class. Inspect the plant "
        "carefully and consult a local agricultural specialist for guidance.",
    )


def validate_uploaded_image(uploaded_file) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Safely open and validate an uploaded image file."""
    try:
        image = Image.open(uploaded_file)
        image.load()  # Force decode to catch corrupted or truncated files
        return image.convert("RGB"), None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Could not read the uploaded file as a valid image: {exc}"


# ---------------------------------------------------------------------------
# Sidebar (renders before inference for responsive perceived speed)
# ---------------------------------------------------------------------------
model, class_names, input_size, gradcam_components, load_error = load_model_bundle(
    str(MODEL_PATH),
    str(CLASS_NAMES_PATH),
)
model_ready = model is not None and load_error is None

with st.sidebar:
    st.header("About this app")
    st.markdown(
        "Detect plant leaf diseases across **15 PlantVillage classes** using a "
        "pretrained **MobileNetV2** deep learning model with **Grad-CAM** visual explanations."
    )
    st.divider()

    st.subheader("System status")
    if model_ready:
        st.success(f"Model ready ({len(class_names)} classes)", title="Loaded")
        st.caption(f"Model file: `models/{MODEL_PATH.name}`")
        st.caption(f"Input dimensions: `{input_size[0]}×{input_size[1]}` RGB")
        gradcam_status = "Supported" if gradcam_components is not None else "Unavailable"
        st.caption(f"Grad-CAM explanation: `{gradcam_status}`")
    else:
        st.error("Model unavailable", title="Load error")
        st.caption(load_error)

    st.divider()
    show_gradcam = st.toggle(
        "Show Grad-CAM visualization",
        value=True,
        help="Highlights leaf regions that most influenced the model's prediction.",
        disabled=not model_ready or gradcam_components is None,
    )
    st.caption(
        "Preprocessing matches training: RGB conversion, resize to "
        f"`{input_size[0]}×{input_size[1]}`, and MobileNetV2 `preprocess_input` applied once."
    )

# ---------------------------------------------------------------------------
# Main page header
# ---------------------------------------------------------------------------
st.title("Automated plant disease detection")
st.markdown(
    "Upload a clear photo of a single pepper, potato, or tomato leaf (JPG, JPEG, or PNG) "
    "to identify the most likely condition, view top-3 confidence scores, and inspect "
    "which regions influenced the model."
)

if not model_ready:
    st.error(load_error, title="Cannot run predictions")
else:
    st.divider()

    # -----------------------------------------------------------------------
    # Upload control
    # -----------------------------------------------------------------------
    uploaded_file = st.file_uploader(
        "Upload a plant leaf image (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        help="Clear, well-lit photos of a single leaf work best.",
    )

    if uploaded_file is None:
        st.info(
            "Choose a JPG, JPEG, or PNG leaf image above to see the predicted disease, "
            "top-3 probabilities, and Grad-CAM explanation.",
            title="Ready to analyze",
        )
    else:
        image, img_error = validate_uploaded_image(uploaded_file)
        if img_error is not None or image is None:
            st.error(img_error or "Invalid image upload.", title="Invalid image file")
        else:
            # ---------------------------------------------------------------
            # Inference
            # ---------------------------------------------------------------
            prediction_ok = False
            try:
                with st.spinner("Analyzing leaf image..."):
                    preprocessed_batch = preprocess_pil_image(image, target_size=input_size)
                    _, top_results = predict_top_k(
                        model=model,
                        preprocessed_batch=preprocessed_batch,
                        class_names=class_names,
                        top_k=MAX_TOP_K,
                    )
                    top_pred = top_results[0]
                    is_healthy = "healthy" in top_pred["class_name"].lower()
                    prediction_ok = True
            except Exception as exc:
                st.error(
                    f"An unexpected error occurred during prediction: {exc}",
                    title="Prediction failed",
                )

            if prediction_ok:
                # -----------------------------------------------------------
                # Results layout
                # -----------------------------------------------------------
                col_image, col_summary = st.columns([1, 1.15], gap="large")

                with col_image:
                    with st.container(border=True):
                        st.subheader("Uploaded leaf image")
                        st.image(
                            image,
                            caption=f"{uploaded_file.name} ({image.width}×{image.height} px)",
                            alt=f"Uploaded plant leaf image named {uploaded_file.name}",
                            width="stretch",
                        )

                with col_summary:
                    with st.container(border=True):
                        st.subheader("Prediction summary")
                        status_label = (
                            "No disease detected (healthy)"
                            if is_healthy
                            else "Potential disease detected"
                        )
                        if is_healthy:
                            st.success(
                                f"{top_pred['display_name']} — {status_label}",
                                title="Primary prediction",
                            )
                        else:
                            st.warning(
                                f"{top_pred['display_name']} — {status_label}",
                                title="Primary prediction",
                            )

                        st.metric(
                            label="Top prediction confidence",
                            value=f"{top_pred['confidence_pct']:.2f}%",
                        )
                        st.caption(f"Model class label: `{top_pred['class_name']}`")

                        st.divider()
                        st.subheader("Top 3 predictions")
                        for item in top_results:
                            label_col, pct_col = st.columns([3.5, 1])
                            with label_col:
                                st.markdown(f"**{item['rank']}. {item['display_name']}**")
                            with pct_col:
                                st.markdown(f"**{item['confidence_pct']:.2f}%**")
                            st.progress(min(max(item["probability"], 0.0), 1.0))

                # -----------------------------------------------------------
                # Informational recommendation (with non-advisory disclaimer)
                # -----------------------------------------------------------
                with st.container(border=True):
                    st.subheader("Informational recommendation")
                    st.markdown(get_recommendation(top_pred["class_name"]))
                    st.caption(
                        "**Disclaimer:** This output is generated by an educational deep "
                        "learning model for informational purposes only and is **not** "
                        "professional agricultural or agronomic advice. Consult a qualified "
                        "local agricultural extension specialist or plant pathologist before "
                        "taking treatment action."
                    )

                # -----------------------------------------------------------
                # Grad-CAM visual explanation
                # -----------------------------------------------------------
                if show_gradcam and gradcam_components is not None:
                    st.subheader("Grad-CAM visual explanation")
                    st.caption(
                        "Warmer (red/yellow) regions indicate areas that contributed most "
                        f"strongly to the predicted class (**{top_pred['display_name']}**)."
                    )
                    try:
                        with st.spinner("Generating Grad-CAM heatmap..."):
                            heatmap_rgb, overlay_rgb = generate_gradcam_images(
                                image=image,
                                preprocessed_batch=preprocessed_batch,
                                class_index=top_pred["class_index"],
                                gradcam_components=gradcam_components,
                            )

                        with st.container(border=True):
                            g_col1, g_col2, g_col3 = st.columns(3)
                            with g_col1:
                                st.image(
                                    image,
                                    caption="Original image",
                                    alt="Original uploaded leaf image for comparison",
                                    width="stretch",
                                )
                            with g_col2:
                                st.image(
                                    heatmap_rgb,
                                    caption="Grad-CAM heatmap",
                                    alt=(
                                        f"Grad-CAM heatmap showing attention areas for "
                                        f"{top_pred['display_name']}"
                                    ),
                                    width="stretch",
                                )
                            with g_col3:
                                st.image(
                                    overlay_rgb,
                                    caption="Heatmap overlay",
                                    alt=(
                                        f"Grad-CAM overlay highlighting leaf regions influencing "
                                        f"the {top_pred['display_name']} prediction"
                                    ),
                                    width="stretch",
                                )
                    except Exception as exc:
                        st.warning(
                            f"Grad-CAM visualization could not be generated for this image: {exc}",
                            title="Grad-CAM skipped",
                        )
