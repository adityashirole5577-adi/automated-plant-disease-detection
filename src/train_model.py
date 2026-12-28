"""
Model Training Module (Phase 4 — CPU-Optimized Baseline)
--------------------------------------------------------
Builds and trains a MobileNetV2 transfer learning classifier for Automated
Plant Disease Detection using the preprocessed data splits created in Phase 3.

CPU-optimized baseline configuration (default):
- Image size              : 160x160x3 (imported from src/data_preprocessing.py)
- Batch size              : 16 (conservative for 8 GB RAM / CPU-only machines)
- Training subset         : 0.25 stratified (all 15 classes represented)
- Validation set          : FULL (3,096 images — never subsetted)
- Test set                : NEVER loaded or touched during training
- Stage 1 (head only)     : 6 epochs, MobileNetV2 backbone frozen
- Stage 2 (fine-tuning)   : disabled by default (enable with --enable-finetune)
- Dataset caching         : none by default (optional disk cache via --cache-mode disk)
- Prefetching             : bounded prefetch(2)
- Data pipeline           : native tf.io / tf.image decoding & resizing
- Class weights           : recalculated from the selected training subset
                            when train_subset_fraction < 1.0

Outputs saved (resolved relative to project root):
- models/plant_disease_mobilenetv2.keras
- reports/training_history.csv
- outputs/training_curves.png
- reports/training_config.json

Usage (from project root):
    # Approved quick CPU baseline (defaults match the approved config):
    python src/train_model.py

    # Full dataset + fine-tuning (for later runs or GPU environments):
    python src/train_model.py --train-subset-fraction 1.0 --head-epochs 10 --enable-finetune
"""

import argparse
import ctypes
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

# ---------------------------------------------------------------------------
# Ensure project root is importable whether run as `python src/train_model.py`
# or `python -m src.train_model`
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (  # noqa: E402
    CLASS_NAMES_JSON_PATH,
    CLASS_WEIGHTS_JSON_PATH,
    IMG_SIZE,
    MODELS_DIR,
    PREFETCH_BUFFER,
    REPORTS_DIR,
    SEED,
    SPLITS_CSV_PATH,
    build_tf_dataset,
    calculate_class_weights,
)

# ---------------------------------------------------------------------------
# Output paths (all resolved relative to PROJECT_ROOT)
# ---------------------------------------------------------------------------
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / ".tf_cache"
MODEL_SAVE_PATH = MODELS_DIR / "plant_disease_mobilenetv2.keras"
HISTORY_CSV_PATH = REPORTS_DIR / "training_history.csv"
CURVES_PNG_PATH = OUTPUTS_DIR / "training_curves.png"
CONFIG_JSON_PATH = REPORTS_DIR / "training_config.json"

# ---------------------------------------------------------------------------
# CPU-optimized baseline hyperparameters
# ---------------------------------------------------------------------------
INPUT_SHAPE: Tuple[int, int, int] = (IMG_SIZE[0], IMG_SIZE[1], 3)
DROPOUT_RATE: float = 0.30
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_TRAIN_SUBSET_FRACTION: float = 0.25
DEFAULT_CACHE_MODE: str = "none"

# Stage 1: Frozen backbone (feature extraction)
HEAD_EPOCHS: int = 6
HEAD_LEARNING_RATE: float = 5e-4

# Stage 2: Fine-tuning last layers (disabled by default for CPU baseline)
FINE_TUNE_EPOCHS: int = 5
FINE_TUNE_LEARNING_RATE: float = 1e-5
FINE_TUNE_LAST_N_LAYERS: int = 30

# Callback patience values
EARLY_STOPPING_PATIENCE: int = 3
REDUCE_LR_PATIENCE: int = 2
MIN_LEARNING_RATE: float = 1e-6


def set_reproducible_seeds(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def _get_system_ram_gb() -> Tuple[Optional[float], Optional[float]]:
    """Return (total_ram_gb, available_ram_gb) without requiring external packages."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024 ** 3), 2),
                    round(stat.ullAvailPhys / (1024 ** 3), 2),
                )
        elif Path("/proc/meminfo").exists():
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as file:
                for line in file:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = float(parts[1])
            total_kb = info.get("MemTotal")
            avail_kb = info.get("MemAvailable", info.get("MemFree"))
            if total_kb and avail_kb:
                return (
                    round(total_kb / (1024 ** 2), 2),
                    round(avail_kb / (1024 ** 2), 2),
                )
    except OSError:
        pass
    return None, None


def detect_hardware_and_batch_size(override_batch_size: Optional[int] = None) -> Tuple[Dict, int]:
    """Inspect available CPU/GPU/RAM and pick a conservative batch size."""
    gpus = tf.config.list_physical_devices("GPU")
    cpus = tf.config.list_physical_devices("CPU")

    # Enable dynamic GPU memory growth if a GPU is available
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    total_ram_gb, available_ram_gb = _get_system_ram_gb()
    has_gpu = len(gpus) > 0

    if override_batch_size is not None:
        if override_batch_size <= 0:
            raise ValueError(f"--batch-size must be positive, got {override_batch_size}.")
        batch_size = override_batch_size
        batch_reason = "user override"
    elif has_gpu:
        batch_size = 32
        batch_reason = "GPU detected"
    elif total_ram_gb is not None and total_ram_gb < 12.0:
        batch_size = DEFAULT_BATCH_SIZE
        batch_reason = f"conservative CPU setting (total RAM {total_ram_gb:.2f} GB < 12 GB)"
    else:
        batch_size = 32
        batch_reason = "CPU default"

    device_info = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "cpu_logical_cores": os.cpu_count(),
        "cpu_devices": [d.name for d in cpus],
        "gpu_devices": [d.name for d in gpus],
        "active_device": "GPU" if has_gpu else "CPU",
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": available_ram_gb,
        "selected_batch_size": batch_size,
        "batch_size_reason": batch_reason,
    }
    return device_info, batch_size


def load_class_names(path: Path = CLASS_NAMES_JSON_PATH) -> List[str]:
    """Load the ordered list of class names generated in Phase 3."""
    if not path.exists():
        raise FileNotFoundError(
            f"Class names file not found: {path}. Run src/data_preprocessing.py first."
        )
    with path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid or empty class names list in: {path}")
    return class_names


def load_class_weights(path: Path = CLASS_WEIGHTS_JSON_PATH) -> Dict[int, float]:
    """Load training class weights saved in Phase 3 as {int_label: float_weight}."""
    if not path.exists():
        raise FileNotFoundError(
            f"Class weights file not found: {path}. Run src/data_preprocessing.py first."
        )
    with path.open("r", encoding="utf-8") as file:
        raw_weights = json.load(file)

    class_weights: Dict[int, float] = {}
    for key, value in raw_weights.items():
        if isinstance(value, dict) and "weight" in value:
            class_weights[int(key)] = float(value["weight"])
        else:
            class_weights[int(key)] = float(value)

    if not class_weights:
        raise ValueError(f"No class weights found in: {path}")
    return class_weights


def load_train_val_splits(splits_csv_path: Path = SPLITS_CSV_PATH) -> Tuple[pd.DataFrame, int, int]:
    """Load ONLY the training and validation rows from dataset_splits.csv.

    The test split is deliberately excluded here so it cannot leak into
    training, hyperparameter selection, or early stopping.
    """
    if not splits_csv_path.exists():
        raise FileNotFoundError(
            f"Dataset splits CSV not found: {splits_csv_path}. "
            "Run src/data_preprocessing.py first."
        )

    full_df = pd.read_csv(splits_csv_path)
    required_cols = {"image_path", "class_name", "class_label", "split"}
    missing_cols = required_cols - set(full_df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in {splits_csv_path}: {sorted(missing_cols)}"
        )

    # Strictly filter out the test split
    train_val_df = full_df[full_df["split"].isin(["train", "validation"])].copy()
    train_count = int((train_val_df["split"] == "train").sum())
    val_count = int((train_val_df["split"] == "validation").sum())

    if train_count == 0 or val_count == 0:
        raise ValueError(
            f"Expected non-empty train and validation splits, got "
            f"train={train_count}, validation={val_count}."
        )
    return train_val_df, train_count, val_count


def select_stratified_train_subset(
    train_val_df: pd.DataFrame,
    class_names: List[str],
    subset_fraction: float = DEFAULT_TRAIN_SUBSET_FRACTION,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, int, int]:
    """Select a stratified subset of the TRAINING split only.

    The full validation split is preserved untouched. All classes must remain
    represented in the resulting training subset.
    """
    if not (0.0 < subset_fraction <= 1.0):
        raise ValueError(
            f"--train-subset-fraction must be in (0.0, 1.0], got {subset_fraction}."
        )

    train_df = train_val_df[train_val_df["split"] == "train"].copy()
    val_df = train_val_df[train_val_df["split"] == "validation"].copy()

    if subset_fraction < 1.0:
        selected_train_df, _ = train_test_split(
            train_df,
            train_size=subset_fraction,
            stratify=train_df["class_label"],
            random_state=seed,
            shuffle=True,
        )
        selected_train_df = selected_train_df.reset_index(drop=True)
    else:
        selected_train_df = train_df.reset_index(drop=True)

    # Verify all classes remain represented
    expected_labels = set(range(len(class_names)))
    present_labels = set(selected_train_df["class_label"].unique())
    missing = expected_labels - present_labels
    if missing:
        missing_names = [class_names[i] for i in sorted(missing)]
        raise RuntimeError(
            f"Training subset (fraction={subset_fraction}) is missing class(es): {missing_names}. "
            "Increase --train-subset-fraction so every class is represented."
        )

    combined_df = pd.concat([selected_train_df, val_df], ignore_index=True)
    return combined_df, len(selected_train_df), len(val_df)


def build_mobilenetv2_model(
    num_classes: int,
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = HEAD_LEARNING_RATE,
    dropout_rate: float = DROPOUT_RATE,
) -> Tuple[keras.Model, keras.Model]:
    """Build and compile a frozen MobileNetV2 transfer learning model.

    Raises:
        RuntimeError: If ImageNet pretrained weights cannot be loaded/downloaded.
                      Never silently falls back to random weights.

    Returns:
        Tuple of (full_model, base_model).
    """
    try:
        base_model = MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to download or load MobileNetV2 ImageNet pretrained weights.\n"
            f"Details: {exc}\n"
            "Check your internet connection or Keras cache permissions and retry. "
            "Training was stopped intentionally rather than falling back to random weights."
        ) from exc

    # Stage 1: Freeze entire pretrained backbone
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    # Pass training=False so BatchNormalization stays in inference mode
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="disease_classifier",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_PlantDisease")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def configure_fine_tuning(
    model: keras.Model,
    base_model: keras.Model,
    last_n_layers: int = FINE_TUNE_LAST_N_LAYERS,
    learning_rate: float = FINE_TUNE_LEARNING_RATE,
) -> Tuple[int, int]:
    """Unfreeze the final layers of MobileNetV2 while keeping BatchNorm frozen.

    Returns:
        Tuple of (unfrozen_layer_count, frozen_bn_layer_count).
    """
    if last_n_layers <= 0 or last_n_layers > len(base_model.layers):
        raise ValueError(
            f"last_n_layers must be between 1 and {len(base_model.layers)}, "
            f"got {last_n_layers}."
        )

    base_model.trainable = True
    freeze_until = len(base_model.layers) - last_n_layers

    unfrozen_count = 0
    frozen_bn_count = 0

    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until:
            layer.trainable = False
        elif isinstance(layer, layers.BatchNormalization):
            # Keep BatchNormalization layers frozen for stable fine-tuning
            layer.trainable = False
            frozen_bn_count += 1
        else:
            layer.trainable = True
            unfrozen_count += 1

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return unfrozen_count, frozen_bn_count


def _history_to_dataframe(
    history: keras.callbacks.History,
    stage_name: str,
    start_epoch: int,
) -> pd.DataFrame:
    """Convert a Keras History object into a tidy DataFrame."""
    hist = history.history
    num_epochs = len(hist.get("loss", []))
    epochs = list(range(start_epoch, start_epoch + num_epochs))

    lr_values = hist.get("learning_rate", hist.get("lr", [None] * num_epochs))
    return pd.DataFrame(
        {
            "epoch": epochs,
            "stage": stage_name,
            "loss": hist.get("loss", []),
            "accuracy": hist.get("accuracy", []),
            "val_loss": hist.get("val_loss", []),
            "val_accuracy": hist.get("val_accuracy", []),
            "learning_rate": [float(v) if v is not None else None for v in lr_values],
        }
    )


def plot_training_curves(
    history_df: pd.DataFrame,
    save_path: Path = CURVES_PNG_PATH,
    fine_tune_start_epoch: Optional[int] = None,
) -> None:
    """Plot and save training & validation accuracy and loss curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = history_df["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy subplot
    axes[0].plot(epochs, history_df["accuracy"], marker="o", linewidth=2, label="Train Accuracy")
    axes[0].plot(epochs, history_df["val_accuracy"], marker="s", linewidth=2, label="Validation Accuracy")
    if fine_tune_start_epoch is not None:
        axes[0].axvline(
            fine_tune_start_epoch - 0.5,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label="Fine-tuning Start",
        )
    axes[0].set_title("Training vs Validation Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Loss subplot
    axes[1].plot(epochs, history_df["loss"], marker="o", linewidth=2, label="Train Loss")
    axes[1].plot(epochs, history_df["val_loss"], marker="s", linewidth=2, label="Validation Loss")
    if fine_tune_start_epoch is not None:
        axes[1].axvline(
            fine_tune_start_epoch - 0.5,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label="Fine-tuning Start",
        )
    axes[1].set_title("Training vs Validation Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        f"MobileNetV2 Training Curves ({IMG_SIZE[0]}×{IMG_SIZE[1]}, PlantVillage)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_callbacks(
    checkpoint_path: Path,
    initial_best_val_loss: Optional[float] = None,
) -> List[keras.callbacks.Callback]:
    """Create EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=initial_best_val_loss,
            verbose=1,
        ),
    ]


def train(
    head_epochs: int = HEAD_EPOCHS,
    fine_tune_epochs: int = FINE_TUNE_EPOCHS,
    fine_tune_layers: int = FINE_TUNE_LAST_N_LAYERS,
    enable_finetune: bool = False,
    override_batch_size: Optional[int] = None,
    train_subset_fraction: float = DEFAULT_TRAIN_SUBSET_FRACTION,
    cache_mode: str = DEFAULT_CACHE_MODE,
    model_output_path: Path = MODEL_SAVE_PATH,
) -> None:
    """Run the MobileNetV2 training workflow (CPU-optimized by default)."""
    if cache_mode not in {"none", "disk"}:
        raise ValueError(f"--cache-mode must be 'none' or 'disk', got '{cache_mode}'.")

    overall_start = time.time()
    set_reproducible_seeds(SEED)

    # Ensure output folders exist
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"PHASE 4: MODEL TRAINING (MobileNetV2, {IMG_SIZE[0]}×{IMG_SIZE[1]})")
    print("=" * 72)

    # 1. Hardware & memory check
    device_info, batch_size = detect_hardware_and_batch_size(override_batch_size)
    print("\nHardware & Environment:")
    print(f"  Active device       : {device_info['active_device']}")
    print(f"  CPU cores           : {device_info['cpu_logical_cores']}")
    print(f"  GPU devices         : {device_info['gpu_devices'] or 'None'}")
    print(
        f"  System RAM          : total={device_info['total_ram_gb']} GB, "
        f"available={device_info['available_ram_gb']} GB"
    )
    print(f"  Image size          : {IMG_SIZE[0]}×{IMG_SIZE[1]}×3")
    print(f"  Selected batch size : {batch_size} ({device_info['batch_size_reason']})")
    print(f"  Cache mode          : {cache_mode} | Prefetch buffer: {PREFETCH_BUFFER}")
    print(f"  Random seed         : {SEED}")

    # 2. Load class names and strictly train/validation splits (NO test split!)
    class_names = load_class_names(CLASS_NAMES_JSON_PATH)
    num_classes = len(class_names)
    full_train_val_df, full_train_count, full_val_count = load_train_val_splits(SPLITS_CSV_PATH)

    # 3. Select optional stratified training subset (validation stays FULL)
    active_df, train_count, val_count = select_stratified_train_subset(
        train_val_df=full_train_val_df,
        class_names=class_names,
        subset_fraction=train_subset_fraction,
        seed=SEED,
    )

    # 4. Recalculate class weights from the actual subset when subset_fraction < 1.0
    if train_subset_fraction < 1.0:
        class_weights = calculate_class_weights(active_df, num_classes=num_classes)
        class_weights_source = "recalculated_from_train_subset"
    else:
        class_weights = load_class_weights(CLASS_WEIGHTS_JSON_PATH)
        class_weights_source = CLASS_WEIGHTS_JSON_PATH.relative_to(PROJECT_ROOT).as_posix()

    print("\nDataset Loaded (test split strictly excluded):")
    print(f"  Classes             : {num_classes} (all {num_classes} present in train & val)")
    print(
        f"  Training images     : {train_count:,} / {full_train_count:,} "
        f"(fraction={train_subset_fraction:.2f}, augmentation ON)"
    )
    print(f"  Validation images   : {val_count:,} / {full_val_count:,} (FULL, augmentation OFF)")
    print("  Test images loaded  : 0")
    print("  Data pipeline       : native tf.io + tf.image -> MobileNetV2 preprocess_input (once)")
    print(f"  Class weights       : {class_weights_source}")

    # 5. Optional disk caching (placed BEFORE augmentation in build_tf_dataset)
    train_cache_path: Optional[Path] = None
    val_cache_path: Optional[Path] = None
    if cache_mode == "disk":
        tag = f"{IMG_SIZE[0]}x{IMG_SIZE[1]}_f{int(round(train_subset_fraction * 100))}"
        train_cache_path = CACHE_DIR / f"train_{tag}.cache"
        val_cache_path = CACHE_DIR / f"val_{IMG_SIZE[0]}x{IMG_SIZE[1]}.cache"
        print(f"  Disk cache dir      : {CACHE_DIR}")

    # 6. Reuse native tf.data pipeline from src/data_preprocessing.py
    train_ds = build_tf_dataset(
        active_df,
        split_name="train",
        batch_size=batch_size,
        img_size=IMG_SIZE,
        seed=SEED,
        cache_path=train_cache_path,
        prefetch_buffer=PREFETCH_BUFFER,
    )
    val_ds = build_tf_dataset(
        active_df,
        split_name="validation",
        batch_size=batch_size,
        img_size=IMG_SIZE,
        seed=SEED,
        cache_path=val_cache_path,
        prefetch_buffer=PREFETCH_BUFFER,
    )

    # 7. Build frozen MobileNetV2 model with ImageNet weights
    print(f"\nBuilding MobileNetV2 ({INPUT_SHAPE}) with ImageNet pretrained weights...")
    model, base_model = build_mobilenetv2_model(
        num_classes=num_classes,
        input_shape=INPUT_SHAPE,
        learning_rate=HEAD_LEARNING_RATE,
        dropout_rate=DROPOUT_RATE,
    )
    trainable_params_stage1 = int(
        sum(np.prod(v.shape) for v in model.trainable_weights)
    )
    total_params = int(model.count_params())
    print(f"  Model input shape   : {model.input_shape}")
    print(f"  Total parameters    : {total_params:,}")
    print(f"  Trainable (Stage 1) : {trainable_params_stage1:,} (classification head only)")
    print(f"  Checkpoint target   : {model_output_path}")

    # 8. Stage 1: Train classification head with frozen backbone
    print("\n" + "-" * 72)
    print(
        f"STAGE 1: Feature Extraction — up to {head_epochs} epochs "
        f"(lr={HEAD_LEARNING_RATE}, batch_size={batch_size})"
    )
    print("-" * 72)
    stage1_start = time.time()
    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(model_output_path),
        verbose=1,
    )
    stage1_duration = time.time() - stage1_start

    stage1_df = _history_to_dataframe(history_stage1, stage_name="feature_extraction", start_epoch=1)
    best_stage1_val_loss = float(stage1_df["val_loss"].min())
    history_frames = [stage1_df]

    # 9. Stage 2: Optional fine-tuning (disabled by default for CPU baseline)
    fine_tune_ran = False
    fine_tune_start_epoch: Optional[int] = None
    unfrozen_layers_count = 0
    frozen_bn_count = 0
    stage2_duration = 0.0
    trainable_params_stage2 = 0

    if enable_finetune and fine_tune_epochs > 0:
        fine_tune_ran = True
        fine_tune_start_epoch = len(stage1_df) + 1
        unfrozen_layers_count, frozen_bn_count = configure_fine_tuning(
            model=model,
            base_model=base_model,
            last_n_layers=fine_tune_layers,
            learning_rate=FINE_TUNE_LEARNING_RATE,
        )
        trainable_params_stage2 = int(
            sum(np.prod(v.shape) for v in model.trainable_weights)
        )

        print("\n" + "-" * 72)
        print(
            f"STAGE 2: Fine-Tuning — up to {fine_tune_epochs} epochs "
            f"(last {fine_tune_layers} base layers, {unfrozen_layers_count} unfrozen, "
            f"{frozen_bn_count} BatchNorm kept frozen, lr={FINE_TUNE_LEARNING_RATE})"
        )
        print(f"  Trainable (Stage 2) : {trainable_params_stage2:,}")
        print(f"  Best Stage 1 val_loss threshold for checkpoint: {best_stage1_val_loss:.4f}")
        print("-" * 72)

        stage2_start = time.time()
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=make_callbacks(
                model_output_path,
                initial_best_val_loss=best_stage1_val_loss,
            ),
            verbose=1,
        )
        stage2_duration = time.time() - stage2_start
        stage2_df = _history_to_dataframe(
            history_stage2,
            stage_name="fine_tuning",
            start_epoch=fine_tune_start_epoch,
        )
        history_frames.append(stage2_df)
    else:
        print("\n[INFO] Stage 2 fine-tuning disabled (pass --enable-finetune to enable).")

    # 10. Combine and save history CSV + training curves PNG
    history_df = pd.concat(history_frames, ignore_index=True)
    history_df.to_csv(HISTORY_CSV_PATH, index=False)
    plot_training_curves(
        history_df=history_df,
        save_path=CURVES_PNG_PATH,
        fine_tune_start_epoch=fine_tune_start_epoch,
    )

    total_duration = time.time() - overall_start
    best_row = history_df.loc[history_df["val_loss"].idxmin()]
    final_row = history_df.iloc[-1]

    # 11. Save training configuration & real summary metrics JSON
    config_payload = {
        "project": "Automated Plant Disease Detection Using Deep Learning and Cloud Deployment",
        "phase": "Phase 4 - Model Building and Training (CPU-Optimized Baseline)",
        "architecture": "MobileNetV2",
        "pretrained_weights": "imagenet",
        "include_top": False,
        "image_size": list(IMG_SIZE),
        "input_shape": list(INPUT_SHAPE),
        "num_classes": num_classes,
        "dropout_rate": DROPOUT_RATE,
        "loss_function": "sparse_categorical_crossentropy",
        "optimizer": "Adam",
        "random_seed": SEED,
        "data_pipeline": "native tf.io + tf.image (multithreaded)",
        "cache_mode": cache_mode,
        "prefetch_buffer": PREFETCH_BUFFER,
        "train_subset_fraction": train_subset_fraction,
        "train_images_total_split": full_train_count,
        "train_images_used": train_count,
        "validation_images": val_count,
        "test_images_used_in_training": 0,
        "used_class_weights": True,
        "class_weights_source": class_weights_source,
        "class_weights_used": {
            str(idx): {"class_name": class_names[idx], "weight": round(weight, 6)}
            for idx, weight in sorted(class_weights.items())
        },
        "batch_size": batch_size,
        "stage_1_feature_extraction": {
            "planned_epochs": head_epochs,
            "completed_epochs": int(len(stage1_df)),
            "learning_rate": HEAD_LEARNING_RATE,
            "trainable_parameters": trainable_params_stage1,
            "duration_seconds": round(stage1_duration, 2),
        },
        "stage_2_fine_tuning": {
            "executed": fine_tune_ran,
            "planned_epochs": fine_tune_epochs if fine_tune_ran else 0,
            "completed_epochs": int(len(history_df) - len(stage1_df)),
            "learning_rate": FINE_TUNE_LEARNING_RATE if fine_tune_ran else None,
            "last_n_base_layers": fine_tune_layers if fine_tune_ran else 0,
            "unfrozen_base_layers": unfrozen_layers_count,
            "frozen_batchnorm_layers": frozen_bn_count,
            "trainable_parameters": trainable_params_stage2,
            "duration_seconds": round(stage2_duration, 2),
        },
        "callbacks": {
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "reduce_lr_patience": REDUCE_LR_PATIENCE,
            "reduce_lr_factor": 0.5,
            "min_learning_rate": MIN_LEARNING_RATE,
            "checkpoint_monitor": "val_loss",
        },
        "hardware": device_info,
        "total_duration_seconds": round(total_duration, 2),
        "best_epoch_metrics": {
            "epoch": int(best_row["epoch"]),
            "stage": str(best_row["stage"]),
            "train_loss": round(float(best_row["loss"]), 6),
            "train_accuracy": round(float(best_row["accuracy"]), 6),
            "val_loss": round(float(best_row["val_loss"]), 6),
            "val_accuracy": round(float(best_row["val_accuracy"]), 6),
        },
        "final_epoch_metrics": {
            "epoch": int(final_row["epoch"]),
            "stage": str(final_row["stage"]),
            "train_loss": round(float(final_row["loss"]), 6),
            "train_accuracy": round(float(final_row["accuracy"]), 6),
            "val_loss": round(float(final_row["val_loss"]), 6),
            "val_accuracy": round(float(final_row["val_accuracy"]), 6),
        },
        "artifacts": {
            "best_model": model_output_path.relative_to(PROJECT_ROOT).as_posix()
            if model_output_path.is_relative_to(PROJECT_ROOT)
            else str(model_output_path),
            "training_history_csv": HISTORY_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "training_curves_png": CURVES_PNG_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "training_config_json": CONFIG_JSON_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "class_names_json": CLASS_NAMES_JSON_PATH.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    with CONFIG_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(config_payload, file, indent=2)

    # 12. Print actual summary
    print("\n" + "=" * 72)
    print("TRAINING COMPLETE — ACTUAL RESULTS SUMMARY")
    print("=" * 72)
    print(f"Active device            : {device_info['active_device']}")
    print(f"Image size               : {IMG_SIZE[0]}×{IMG_SIZE[1]}")
    print(f"Train images used        : {train_count:,} (fraction={train_subset_fraction:.2f})")
    print(f"Validation images        : {val_count:,} (full)")
    print(f"Total duration           : {total_duration:.2f} s ({total_duration / 60:.2f} min)")
    print(f"Stage 1 duration         : {stage1_duration:.2f} s ({len(stage1_df)} epochs)")
    if fine_tune_ran:
        print(
            f"Stage 2 duration         : {stage2_duration:.2f} s "
            f"({len(history_df) - len(stage1_df)} epochs)"
        )
    print("\nBest Checkpoint (lowest val_loss):")
    print(
        f"  Epoch {int(best_row['epoch'])} ({best_row['stage']}): "
        f"loss={float(best_row['loss']):.4f}, acc={float(best_row['accuracy']):.4f}, "
        f"val_loss={float(best_row['val_loss']):.4f}, val_acc={float(best_row['val_accuracy']):.4f}"
    )
    print("\nFinal Completed Epoch:")
    print(
        f"  Epoch {int(final_row['epoch'])} ({final_row['stage']}): "
        f"loss={float(final_row['loss']):.4f}, acc={float(final_row['accuracy']):.4f}, "
        f"val_loss={float(final_row['val_loss']):.4f}, val_acc={float(final_row['val_accuracy']):.4f}"
    )
    print("\nSaved Outputs:")
    print(f"  Best model               : {model_output_path}")
    print(f"  Training history CSV     : {HISTORY_CSV_PATH}")
    print(f"  Training curves PNG      : {CURVES_PNG_PATH}")
    print(f"  Training config JSON     : {CONFIG_JSON_PATH}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (defaults match the approved CPU-optimized baseline)."""
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 on the PlantVillage dataset (train + validation only)."
    )
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=HEAD_EPOCHS,
        help=f"Maximum epochs for Stage 1 frozen-base training (default: {HEAD_EPOCHS}).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=FINE_TUNE_EPOCHS,
        help=f"Maximum epochs for Stage 2 fine-tuning when enabled (default: {FINE_TUNE_EPOCHS}).",
    )
    parser.add_argument(
        "--finetune-layers",
        type=int,
        default=FINE_TUNE_LAST_N_LAYERS,
        help=f"Number of final MobileNetV2 layers to consider for fine-tuning (default: {FINE_TUNE_LAST_N_LAYERS}).",
    )
    parser.add_argument(
        "--enable-finetune",
        action="store_true",
        help="Enable Stage 2 fine-tuning (disabled by default for the fast CPU baseline).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Training/validation batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--train-subset-fraction",
        type=float,
        default=DEFAULT_TRAIN_SUBSET_FRACTION,
        help=(
            "Fraction of the training split to use via stratified sampling "
            f"(default: {DEFAULT_TRAIN_SUBSET_FRACTION}; use 1.0 for full training set)."
        ),
    )
    parser.add_argument(
        "--cache-mode",
        choices=["none", "disk"],
        default=DEFAULT_CACHE_MODE,
        help=f"Dataset caching strategy (default: {DEFAULT_CACHE_MODE}). Never caches full dataset in RAM.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_SAVE_PATH,
        help=f"Output path for the best saved Keras model (default: {MODEL_SAVE_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 4 training."""
    args = parse_args()
    try:
        train(
            head_epochs=args.head_epochs,
            fine_tune_epochs=args.finetune_epochs,
            fine_tune_layers=args.finetune_layers,
            enable_finetune=args.enable_finetune,
            override_batch_size=args.batch_size,
            train_subset_fraction=args.train_subset_fraction,
            cache_mode=args.cache_mode,
            model_output_path=args.model_path.resolve()
            if not args.model_path.is_absolute()
            else args.model_path,
        )
    except Exception as exc:
        print(f"\n[ERROR] Training aborted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
