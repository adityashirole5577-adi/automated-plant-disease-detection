"""
Model Evaluation Module (Phase 5)
---------------------------------
Evaluates the trained MobileNetV2 model strictly on the untouched test split
from reports/dataset_splits.csv without retraining, fine-tuning, or modifying
the saved model.

Tasks performed:
1. Load the saved Keras model (default: models/plant_disease_mobilenetv2_160_baseline.keras)
   and ordered class names from models/class_names.json.
2. Verify model output dimensions match the 15 classes.
3. Read the model's actual spatial input size (H, W) dynamically.
4. Load ONLY the untouched 'test' split (zero train/validation rows loaded)
   and verify all 15 classes are present.
5. Reuse src/data_preprocessing.py build_tf_dataset(..., split_name="test")
   for identical MobileNetV2 preprocess_input normalization with NO augmentation.
6. Run batched inference (low RAM footprint) over the entire test set.
7. Compute real overall and per-class metrics:
   - Accuracy
   - Precision, Recall, F1-score (macro and weighted)
   - Per-class classification report
   - Confusion matrix
8. Generate Grad-CAM visualizations for sample correctly and incorrectly
   classified test images (when supported by the MobileNetV2 architecture)
   using pre-softmax logits and tf.GradientTape.

Saved outputs (all relative to project root):
- outputs/confusion_matrix.png
- outputs/gradcam/*.png
- reports/classification_report.csv
- reports/classification_report.json
- reports/confusion_matrix.csv
- reports/test_metrics.json

Usage (from project root):
    python src/evaluate_model.py
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

# ---------------------------------------------------------------------------
# Ensure project root is importable whether run as `python src/evaluate_model.py`
# or `python -m src.evaluate_model`
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (  # noqa: E402
    CLASS_NAMES_JSON_PATH,
    IMG_SIZE,
    MODELS_DIR,
    PREFETCH_BUFFER,
    REPORTS_DIR,
    SEED,
    SPLITS_CSV_PATH,
    build_tf_dataset,
    preprocess_for_mobilenet,
)

# ---------------------------------------------------------------------------
# Project paths (all resolved relative to PROJECT_ROOT)
# ---------------------------------------------------------------------------
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"

DEFAULT_MODEL_PATH = MODELS_DIR / "plant_disease_mobilenetv2_160_baseline.keras"
CONFUSION_MATRIX_PNG_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CONFUSION_MATRIX_CSV_PATH = REPORTS_DIR / "confusion_matrix.csv"
CLASSIFICATION_REPORT_CSV_PATH = REPORTS_DIR / "classification_report.csv"
CLASSIFICATION_REPORT_JSON_PATH = REPORTS_DIR / "classification_report.json"
TEST_METRICS_JSON_PATH = REPORTS_DIR / "test_metrics.json"

DEFAULT_BATCH_SIZE: int = 16
DEFAULT_GRADCAM_SAMPLES: int = 4  # Up to 4 correct + 4 incorrect examples


def get_model_input_size(
    model: keras.Model,
    fallback_size: Tuple[int, int] = IMG_SIZE,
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


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> keras.Model:
    """Load a saved Keras model in read-only mode (compile=False)."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}. "
            "Check the --model-path argument or complete Phase 4 training first."
        )
    # compile=False avoids modifying optimizer state and loads faster for inference
    return keras.models.load_model(model_path, compile=False)


def load_class_names(class_names_path: Path = CLASS_NAMES_JSON_PATH) -> List[str]:
    """Load ordered class labels from models/class_names.json."""
    if not class_names_path.exists():
        raise FileNotFoundError(
            f"Class names file not found at: {class_names_path}. "
            "Run Phase 3 data_preprocessing.py first."
        )
    with class_names_path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid or empty class names list in: {class_names_path}")
    return class_names


def load_test_split(
    splits_csv_path: Path = SPLITS_CSV_PATH,
    class_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load ONLY the untouched test split and verify full class coverage.

    Never loads or touches training or validation rows.
    """
    if not splits_csv_path.exists():
        raise FileNotFoundError(
            f"Dataset splits CSV not found at: {splits_csv_path}. "
            "Run Phase 3 data_preprocessing.py first."
        )

    full_df = pd.read_csv(splits_csv_path)
    required_cols = {"image_path", "class_name", "class_label", "split"}
    missing_cols = required_cols - set(full_df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in {splits_csv_path}: {sorted(missing_cols)}"
        )

    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with split == 'test' found in: {splits_csv_path}")

    if class_names is not None:
        expected_labels = set(range(len(class_names)))
        present_labels = set(test_df["class_label"].astype(int).unique())
        missing = expected_labels - present_labels
        if missing:
            missing_names = [class_names[i] for i in sorted(missing)]
            raise RuntimeError(
                f"Test split is missing expected class(es): {missing_names}"
            )

        # Verify label -> class_name ordering matches models/class_names.json
        label_name_pairs = (
            test_df[["class_label", "class_name"]].drop_duplicates().to_dict("records")
        )
        for pair in label_name_pairs:
            idx = int(pair["class_label"])
            name = str(pair["class_name"])
            if class_names[idx] != name:
                raise RuntimeError(
                    f"Class label mismatch at index {idx}: "
                    f"class_names.json has '{class_names[idx]}', "
                    f"but dataset_splits.csv has '{name}'."
                )

    return test_df


def _to_relative_str(path: Path) -> str:
    """Format paths relative to PROJECT_ROOT when inside the project."""
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    return str(resolved)


def _extract_gradcam_components(model: keras.Model):
    """Locate MobileNetV2 backbone and classifier head layers for Grad-CAM.

    Expected top-level architecture built by src/train_model.py:
        Input -> MobileNetV2(Functional) -> GlobalAveragePooling2D -> Dropout -> Dense
    """
    base_model = None
    gap_layer = None
    dropout_layer = None
    dense_layer = None

    for layer in model.layers:
        if isinstance(layer, keras.Model) and base_model is None:
            base_model = layer
        elif isinstance(layer, keras.layers.GlobalAveragePooling2D) and gap_layer is None:
            gap_layer = layer
        elif isinstance(layer, keras.layers.Dropout) and dropout_layer is None:
            dropout_layer = layer
        elif isinstance(layer, keras.layers.Dense):
            dense_layer = layer

    if base_model is None or gap_layer is None or dense_layer is None:
        return None
    return base_model, gap_layer, dropout_layer, dense_layer


def compute_gradcam_heatmap(
    preprocessed_batch: np.ndarray,
    class_index: int,
    base_model: keras.Model,
    gap_layer: keras.layers.Layer,
    dropout_layer: Optional[keras.layers.Layer],
    dense_layer: keras.layers.Dense,
) -> np.ndarray:
    """Compute a normalized Grad-CAM heatmap in [0, 1] using pre-softmax logits.

    Using pre-softmax logits prevents vanishing gradients when softmax
    confidence is close to 1.0, and executing directly through the nested
    MobileNetV2 Functional model avoids Keras 3 nested-graph errors.
    """
    weights, bias = dense_layer.get_weights()
    weights_tf = tf.constant(weights, dtype=tf.float32)
    bias_tf = tf.constant(bias, dtype=tf.float32)
    inputs_tf = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs = base_model(inputs_tf, training=False)
        tape.watch(conv_outputs)
        pooled = gap_layer(conv_outputs)
        if dropout_layer is not None:
            pooled = dropout_layer(pooled, training=False)
        logits = tf.matmul(pooled, weights_tf) + bias_tf
        target_score = logits[:, class_index]

    grads = tape.gradient(target_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradient computation returned None.")

    # Global-average-pool gradients over spatial dimensions (height, width)
    channel_weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    feature_map = conv_outputs[0]  # (H_feat, W_feat, C)
    heatmap = tf.reduce_sum(feature_map * channel_weights, axis=-1)

    # Keep only positive influence (ReLU) and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0.0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def _short_slug(text: str, max_len: int = 36) -> str:
    """Create a safe, concise filename fragment from a class name."""
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text)
    return cleaned[:max_len].strip("_")


def save_gradcam_visualizations(
    model: keras.Model,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str],
    input_size: Tuple[int, int],
    max_per_group: int = DEFAULT_GRADCAM_SAMPLES,
    output_dir: Path = GRADCAM_DIR,
) -> Dict:
    """Generate side-by-side Grad-CAM figures for correct and incorrect samples."""
    components = _extract_gradcam_components(model)
    if components is None:
        print(
            "[WARNING] Grad-CAM skipped: could not locate expected "
            "(Functional backbone -> GAP -> Dense) layers in saved model."
        )
        return {"supported": False, "saved_files": [], "correct_count": 0, "incorrect_count": 0}

    base_model, gap_layer, dropout_layer, dense_layer = components
    output_dir.mkdir(parents=True, exist_ok=True)

    correct_indices = np.where(y_true == y_pred)[0]
    incorrect_indices = np.where(y_true != y_pred)[0]

    # Deterministic selection for reproducibility
    rng = np.random.default_rng(SEED)
    selected_correct = (
        sorted(rng.choice(correct_indices, size=min(max_per_group, len(correct_indices)), replace=False).tolist())
        if len(correct_indices) > 0
        else []
    )
    selected_incorrect = (
        sorted(rng.choice(incorrect_indices, size=min(max_per_group, len(incorrect_indices)), replace=False).tolist())
        if len(incorrect_indices) > 0
        else []
    )

    saved_files: List[str] = []

    def _render_group(indices: List[int], group_label: str) -> None:
        for rank, row_idx in enumerate(indices, start=1):
            rel_path = str(test_df.iloc[row_idx]["image_path"])
            abs_path = PROJECT_ROOT / rel_path
            true_idx = int(y_true[row_idx])
            pred_idx = int(y_pred[row_idx])
            pred_conf = float(y_probs[row_idx, pred_idx]) * 100.0
            true_name = class_names[true_idx]
            pred_name = class_names[pred_idx]

            # Read image with OpenCV, convert BGR->RGB, resize to model input size
            img_bgr = cv2.imread(str(abs_path))
            if img_bgr is None or img_bgr.size == 0:
                print(f"[WARNING] Grad-CAM skipped unreadable image: {rel_path}")
                continue
            img_rgb_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb_resized = cv2.resize(
                img_rgb_orig,
                (input_size[1], input_size[0]),
                interpolation=cv2.INTER_LINEAR,
            )

            # Preprocess ONCE for MobileNetV2
            batch = np.expand_dims(
                preprocess_for_mobilenet(img_rgb_resized.astype(np.float32)),
                axis=0,
            )
            heatmap = compute_gradcam_heatmap(
                preprocessed_batch=batch,
                class_index=pred_idx,
                base_model=base_model,
                gap_layer=gap_layer,
                dropout_layer=dropout_layer,
                dense_layer=dense_layer,
            )

            # Resize heatmap smoothly to original image dimensions for crisp overlay
            orig_h, orig_w = img_rgb_orig.shape[:2]
            heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
            heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)
            overlay_rgb = cv2.addWeighted(img_rgb_orig, 0.58, heatmap_color_rgb, 0.42, 0.0)

            # Save 3-panel visualization: Original | Heatmap | Overlay
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
            axes[0].imshow(img_rgb_orig)
            axes[0].set_title("Original Leaf Image", fontsize=11)
            axes[0].axis("off")

            axes[1].imshow(heatmap_resized, cmap="jet", vmin=0.0, vmax=1.0)
            axes[1].set_title(f"Grad-CAM ({pred_name})", fontsize=10)
            axes[1].axis("off")

            axes[2].imshow(overlay_rgb)
            axes[2].set_title("Grad-CAM Overlay", fontsize=11)
            axes[2].axis("off")

            status_color = "#1B5E20" if group_label == "correct" else "#B71C1C"
            fig.suptitle(
                f"{group_label.upper()}  |  True: {true_name}  |  "
                f"Predicted: {pred_name} ({pred_conf:.1f}%)",
                fontsize=11.5,
                fontweight="bold",
                color=status_color,
            )
            plt.tight_layout()

            if group_label == "correct":
                fname = f"correct_{rank:02d}_{_short_slug(true_name)}.png"
            else:
                fname = (
                    f"incorrect_{rank:02d}_true_{_short_slug(true_name, 22)}"
                    f"_pred_{_short_slug(pred_name, 22)}.png"
                )
            save_path = output_dir / fname
            plt.savefig(save_path, dpi=140, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(_to_relative_str(save_path))

    _render_group(selected_correct, "correct")
    _render_group(selected_incorrect, "incorrect")

    return {
        "supported": True,
        "target_backbone": base_model.name,
        "correct_count": len(selected_correct),
        "incorrect_count": len(selected_incorrect),
        "saved_files": saved_files,
    }


def save_confusion_matrix_outputs(
    cm: np.ndarray,
    class_names: List[str],
    test_accuracy: float,
    total_samples: int,
    csv_path: Path = CONFUSION_MATRIX_CSV_PATH,
    png_path: Path = CONFUSION_MATRIX_PNG_PATH,
) -> None:
    """Save the confusion matrix both as a labeled CSV and as a readable heatmap PNG."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = "true_class"
    cm_df.to_csv(csv_path)

    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Image Count", fontsize=11)

    ticks = np.arange(num_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(class_names, fontsize=8.5)

    # Annotate every cell with its exact integer count
    threshold = cm.max() / 2.0 if cm.size > 0 else 0
    for row in range(num_classes):
        for col in range(num_classes):
            val = int(cm[row, col])
            text_color = "white" if val > threshold else "#1a1a1a"
            ax.text(
                col,
                row,
                f"{val}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.5,
                fontweight="bold" if row == col and val > 0 else "normal",
            )

    ax.set_title(
        f"Test Set Confusion Matrix — MobileNetV2\n"
        f"({total_samples:,} test images | Test Accuracy: {test_accuracy * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Class", fontsize=11.5, labelpad=10)
    ax.set_ylabel("True Class", fontsize=11.5, labelpad=10)

    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate(
    model_path: Path = DEFAULT_MODEL_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    gradcam_samples: int = DEFAULT_GRADCAM_SAMPLES,
) -> None:
    """Run complete, untouched test-set evaluation and save all real reports."""
    start_time = time.time()

    print("=" * 72)
    print("PHASE 5: MODEL EVALUATION (UNTOUCHED TEST SPLIT)")
    print("=" * 72)

    # 1. Load class names and saved model (read-only)
    class_names = load_class_names(CLASS_NAMES_JSON_PATH)
    num_classes = len(class_names)
    model = load_trained_model(model_path)

    # Verify model output dimension matches class_names.json
    model_num_classes = int(model.output_shape[-1])
    if model_num_classes != num_classes:
        raise RuntimeError(
            f"Output dimension mismatch: model outputs {model_num_classes} classes, "
            f"but {CLASS_NAMES_JSON_PATH.name} contains {num_classes} classes."
        )

    actual_input_size = get_model_input_size(model)
    print(f"Model loaded            : {model_path}")
    print(f"Model input size        : {actual_input_size[0]}×{actual_input_size[1]}")
    print(f"Model output classes    : {model_num_classes} (matches class_names.json)")

    # 2. Load ONLY the untouched test split and verify all 15 classes exist
    test_df = load_test_split(SPLITS_CSV_PATH, class_names=class_names)
    total_test_images = len(test_df)
    print(f"Test images loaded      : {total_test_images:,} (train/val strictly excluded)")
    print(f"Classes in test split   : {test_df['class_label'].nunique()} / {num_classes}")
    print(f"Batch size              : {batch_size} | Augmentation: OFF")

    # 3. Reuse exact preprocessing pipeline from src/data_preprocessing.py
    test_ds = build_tf_dataset(
        test_df,
        split_name="test",
        batch_size=batch_size,
        img_size=actual_input_size,
        seed=SEED,
        cache_path=None,
        prefetch_buffer=PREFETCH_BUFFER,
    )

    # 4. Run batched predictions across the entire test set
    print("\nRunning batched inference on test set...")
    y_true = test_df["class_label"].to_numpy(dtype=np.int32)
    y_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_probs, axis=1).astype(np.int32)

    if len(y_pred) != len(y_true):
        raise RuntimeError(
            f"Prediction count mismatch: got {len(y_pred)} predictions for {len(y_true)} test images."
        )

    # 5. Compute real metrics
    test_acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # 6. Save reports & confusion matrix outputs
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    report_df.to_csv(CLASSIFICATION_REPORT_CSV_PATH, index_label="class_or_avg")
    with CLASSIFICATION_REPORT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report_dict, file, indent=2)

    save_confusion_matrix_outputs(
        cm=cm,
        class_names=class_names,
        test_accuracy=test_acc,
        total_samples=total_test_images,
        csv_path=CONFUSION_MATRIX_CSV_PATH,
        png_path=CONFUSION_MATRIX_PNG_PATH,
    )

    # 7. Generate Grad-CAM visualizations for sample correct & incorrect images
    print("\nGenerating Grad-CAM visualizations...")
    gradcam_info = save_gradcam_visualizations(
        model=model,
        test_df=test_df,
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        class_names=class_names,
        input_size=actual_input_size,
        max_per_group=gradcam_samples,
        output_dir=GRADCAM_DIR,
    )

    eval_duration = time.time() - start_time
    correct_total = int(np.sum(y_true == y_pred))
    incorrect_total = int(total_test_images - correct_total)

    # 8. Save overall test metrics JSON
    metrics_payload = {
        "project": "Automated Plant Disease Detection Using Deep Learning and Cloud Deployment",
        "phase": "Phase 5 - Model Evaluation",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": _to_relative_str(model_path),
        "input_size": list(actual_input_size),
        "num_classes": num_classes,
        "test_images_evaluated": total_test_images,
        "correct_predictions": correct_total,
        "incorrect_predictions": incorrect_total,
        "batch_size": batch_size,
        "augmentation_applied": False,
        "preprocessing": "MobileNetV2 preprocess_input (applied once)",
        "metrics": {
            "test_accuracy": round(test_acc, 6),
            "test_accuracy_percent": round(test_acc * 100.0, 2),
            "macro_precision": round(float(macro_p), 6),
            "macro_recall": round(float(macro_r), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_precision": round(float(weighted_p), 6),
            "weighted_recall": round(float(weighted_r), 6),
            "weighted_f1": round(float(weighted_f1), 6),
        },
        "evaluation_duration_seconds": round(eval_duration, 2),
        "gradcam": gradcam_info,
        "artifacts": {
            "confusion_matrix_png": _to_relative_str(CONFUSION_MATRIX_PNG_PATH),
            "confusion_matrix_csv": _to_relative_str(CONFUSION_MATRIX_CSV_PATH),
            "classification_report_csv": _to_relative_str(CLASSIFICATION_REPORT_CSV_PATH),
            "classification_report_json": _to_relative_str(CLASSIFICATION_REPORT_JSON_PATH),
            "test_metrics_json": _to_relative_str(TEST_METRICS_JSON_PATH),
            "gradcam_dir": _to_relative_str(GRADCAM_DIR),
        },
    }
    with TEST_METRICS_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    # 9. Print actual results summary
    print("\n" + "=" * 72)
    print("TEST EVALUATION COMPLETE — ACTUAL RESULTS")
    print("=" * 72)
    print(f"Test images evaluated   : {total_test_images:,}")
    print(f"Correct / Incorrect     : {correct_total:,} / {incorrect_total:,}")
    print(f"Test Accuracy           : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(
        f"Macro Avg (P / R / F1)  : "
        f"{macro_p:.4f} / {macro_r:.4f} / {macro_f1:.4f}"
    )
    print(
        f"Weighted Avg (P / R / F1): "
        f"{weighted_p:.4f} / {weighted_r:.4f} / {weighted_f1:.4f}"
    )
    print(f"Evaluation duration     : {eval_duration:.2f} s ({eval_duration / 60:.2f} min)")
    print(
        f"Grad-CAM saved          : "
        f"{gradcam_info['correct_count']} correct + {gradcam_info['incorrect_count']} incorrect"
    )
    print("\nPer-Class Classification Report:")
    print(report_text)
    print("Saved Outputs:")
    print(f"  Confusion matrix PNG    : {CONFUSION_MATRIX_PNG_PATH}")
    print(f"  Confusion matrix CSV    : {CONFUSION_MATRIX_CSV_PATH}")
    print(f"  Classification CSV      : {CLASSIFICATION_REPORT_CSV_PATH}")
    print(f"  Classification JSON     : {CLASSIFICATION_REPORT_JSON_PATH}")
    print(f"  Test metrics JSON       : {TEST_METRICS_JSON_PATH}")
    print(f"  Grad-CAM directory      : {GRADCAM_DIR}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 5 evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MobileNetV2 model strictly on the test split."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to saved Keras model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for test inference (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--gradcam-samples",
        type=int,
        default=DEFAULT_GRADCAM_SAMPLES,
        help=f"Max Grad-CAM samples per group (correct & incorrect; default: {DEFAULT_GRADCAM_SAMPLES}).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 5 test evaluation."""
    args = parse_args()
    try:
        model_path = (
            args.model_path if args.model_path.is_absolute() else (PROJECT_ROOT / args.model_path).resolve()
        )
        evaluate(
            model_path=model_path,
            batch_size=args.batch_size,
            gradcam_samples=args.gradcam_samples,
        )
    except Exception as exc:
        print(f"\n[ERROR] Evaluation aborted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
