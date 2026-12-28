"""
Data Preprocessing and Splitting Module (Phase 3)
-------------------------------------------------
Implements the complete, reproducible preprocessing pipeline for the
PlantVillage dataset without modifying, moving, or deleting original images.

Key design decisions:
- Uses ONLY the outer 15 class folders inside dataset/PlantVillage/ and
  explicitly excludes the nested duplicate directory
  (dataset/PlantVillage/PlantVillage/) to prevent duplicate images and
  data leakage.
- Excludes unsupported non-image files (e.g., svn-r6Yb5c).
- Resizes images to 160x160 pixels (CPU-optimized MobileNetV2 resolution).
- Converts BGR -> RGB in OpenCV helpers and decodes RGB directly via native
  TensorFlow I/O (tf.io.read_file + tf.image.decode_image) in tf.data pipelines
  to avoid Python GIL bottlenecks on CPU.
- Uses TensorFlow/Keras MobileNetV2 preprocess_input (scales to [-1, 1])
  with NO additional 0-1 normalization afterward.
- Uses stratified 70% / 15% / 15% splits (train / validation / test) with
  fixed random seed 42 and verifies zero path overlap across splits.
- Applies data augmentation to the TRAINING set only (before preprocess_input).
- Computes balanced class weights from the TRAINING set (or selected subset) only.
- Uses bounded prefetch(2) and optional disk caching (disabled by default) to
  stay safe on machines with limited free RAM.

Outputs generated when run directly:
- reports/dataset_splits.csv
- reports/split_summary.csv
- reports/class_weights.json
- models/class_names.json
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------------------------------------------------------------------
# Project paths (resolved dynamically from this file's location)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "PlantVillage"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

SPLITS_CSV_PATH = REPORTS_DIR / "dataset_splits.csv"
SPLIT_SUMMARY_CSV_PATH = REPORTS_DIR / "split_summary.csv"
CLASS_WEIGHTS_JSON_PATH = REPORTS_DIR / "class_weights.json"
CLASS_NAMES_JSON_PATH = MODELS_DIR / "class_names.json"

# ---------------------------------------------------------------------------
# Preprocessing configuration constants
# ---------------------------------------------------------------------------
IMG_SIZE: Tuple[int, int] = (160, 160)  # CPU-optimized MobileNetV2 input size
BATCH_SIZE: int = 16
PREFETCH_BUFFER: int = 2  # Bounded prefetch to avoid RAM spikes on low-RAM CPUs
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
SEED: int = 42
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def identify_outer_class_folders(dataset_dir: Path = DATASET_DIR) -> Tuple[List[Path], List[Path]]:
    """Return the outer class folders and exclude nested duplicate wrapper folders.

    The Kaggle PlantVillage archive contains a nested copy at:
        dataset/PlantVillage/PlantVillage/<class_folders>
    Excluding it prevents duplicate images and train/val/test data leakage.

    Returns:
        Tuple of (outer_class_folders, excluded_nested_folders).
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. "
            "Please place the PlantVillage dataset inside dataset/PlantVillage/."
        )
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory, found a file: {dataset_dir}")

    subdirs = sorted(
        (item for item in dataset_dir.iterdir() if item.is_dir()),
        key=lambda p: p.name.lower(),
    )
    subdir_names = {d.name for d in subdirs}

    class_folders: List[Path] = []
    excluded_folders: List[Path] = []

    for folder in subdirs:
        child_dirs = [child for child in folder.iterdir() if child.is_dir()]
        child_files = [child for child in folder.iterdir() if child.is_file()]

        # Identify nested wrapper/duplicate directory (e.g., PlantVillage/PlantVillage)
        has_matching_siblings = any(
            child.name in subdir_names and child.name != folder.name
            for child in child_dirs
        )
        is_same_name_wrapper = folder.name.lower() == dataset_dir.name.lower()
        if not child_files and child_dirs and (has_matching_siblings or is_same_name_wrapper):
            excluded_folders.append(folder)
        else:
            class_folders.append(folder)

    if not class_folders:
        raise ValueError(f"No valid class folders found inside: {dataset_dir}")

    return class_folders, excluded_folders


def collect_image_paths_and_labels(
    dataset_dir: Path = DATASET_DIR,
) -> Tuple[pd.DataFrame, List[str], List[Path], List[Path]]:
    """Scan outer class folders and collect supported image paths and labels.

    Returns:
        df: DataFrame with columns ['image_path', 'class_name', 'class_label'].
            image_path is stored relative to PROJECT_ROOT using POSIX slashes.
        class_names: Ordered list of class names matching numeric labels 0..N-1.
        excluded_folders: Nested duplicate folders skipped during loading.
        skipped_files: Non-image / unsupported files skipped during loading.
    """
    class_folders, excluded_folders = identify_outer_class_folders(dataset_dir)
    class_names = [folder.name for folder in class_folders]

    records: List[Dict] = []
    skipped_files: List[Path] = []
    seen_resolved_paths = set()

    for label_idx, folder in enumerate(class_folders):
        for file_path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                skipped_files.append(file_path)
                continue

            resolved = file_path.resolve()
            if resolved in seen_resolved_paths:
                continue
            seen_resolved_paths.add(resolved)

            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
            records.append(
                {
                    "image_path": rel_path,
                    "class_name": folder.name,
                    "class_label": label_idx,
                }
            )

    if not records:
        raise ValueError(f"No supported image files found in: {dataset_dir}")

    df = pd.DataFrame(records)
    return df, class_names, excluded_folders, skipped_files


def create_stratified_splits(
    df: pd.DataFrame,
    class_names: List[str],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Split dataset into stratified train / validation / test sets.

    Uses a two-step stratified split with a fixed random seed for exact
    reproducibility, then verifies:
      1. Every class appears in all three splits.
      2. No image path appears in more than one split (zero leakage).
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.4f} "
            f"(train={train_ratio}, val={val_ratio}, test={test_ratio})."
        )

    # Step 1: Split into train (70%) and temporary remainder (30%)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["class_label"],
        random_state=seed,
        shuffle=True,
    )

    # Step 2: Split remainder equally into validation (15%) and test (15%)
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["class_label"],
        random_state=seed,
        shuffle=True,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    # Verification 1: Zero image-path overlap across splits
    train_paths = set(train_df["image_path"])
    val_paths = set(val_df["image_path"])
    test_paths = set(test_df["image_path"])

    train_val_overlap = train_paths & val_paths
    train_test_overlap = train_paths & test_paths
    val_test_overlap = val_paths & test_paths

    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise RuntimeError(
            "Data leakage detected! Overlapping paths found: "
            f"train∩val={len(train_val_overlap)}, "
            f"train∩test={len(train_test_overlap)}, "
            f"val∩test={len(val_test_overlap)}."
        )

    # Verification 2: Every class is present in every split
    expected_labels = set(range(len(class_names)))
    for split_name, split_df in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        present_labels = set(split_df["class_label"].unique())
        missing = expected_labels - present_labels
        if missing:
            missing_names = [class_names[i] for i in sorted(missing)]
            raise RuntimeError(
                f"Split '{split_name}' is missing class(es): {missing_names}"
            )

    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Verification 3: Row conservation
    if len(combined_df) != len(df):
        raise RuntimeError(
            f"Split row count mismatch: expected {len(df)}, got {len(combined_df)}."
        )

    return combined_df


def calculate_class_weights(
    splits_df: pd.DataFrame,
    num_classes: int,
) -> Dict[int, float]:
    """Compute balanced class weights from the TRAINING set only.

    Computing weights strictly on the training split avoids leaking
    validation/test class distribution information into training.
    """
    train_labels = splits_df.loc[splits_df["split"] == "train", "class_label"].to_numpy()
    classes = np.arange(num_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )
    return {int(cls_idx): float(weight) for cls_idx, weight in zip(classes, weights)}


def load_image_with_opencv(
    image_path: Path,
    img_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Read an image with OpenCV, convert BGR to RGB, and resize to img_size.

    Returns:
        RGB image as float32 NumPy array in range [0, 255].
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None or image_bgr.size == 0:
        raise FileNotFoundError(f"Could not read image with OpenCV: {image_path}")

    # OpenCV loads images in BGR order; convert to RGB for MobileNetV2
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, img_size, interpolation=cv2.INTER_AREA)
    return image_resized.astype(np.float32)


def preprocess_for_mobilenet(image_rgb: np.ndarray) -> np.ndarray:
    """Apply MobileNetV2 preprocess_input to scale RGB pixels from [0, 255] to [-1, 1].

    IMPORTANT: Do NOT apply additional 0-1 rescaling before or after this call.
    """
    image_float = np.asarray(image_rgb, dtype=np.float32)
    return preprocess_input(image_float)


def load_and_preprocess_image_cv2(
    image_path: Path,
    img_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Convenience helper for OpenCV-based single-image inference preprocessing."""
    image_rgb = load_image_with_opencv(image_path, img_size=img_size)
    return preprocess_for_mobilenet(image_rgb)


def build_data_augmentation_layer(seed: int = SEED) -> tf.keras.Sequential:
    """Create the training-only data augmentation pipeline.

    Designed to operate on RGB images in the [0, 255] range BEFORE
    MobileNetV2 preprocess_input scales values into [-1, 1].
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed, name="random_horizontal_flip"),
            layers.RandomRotation(0.08, seed=seed, name="random_rotation"),
            layers.RandomZoom(0.10, seed=seed, name="random_zoom"),
            layers.RandomBrightness(
                factor=0.10,
                value_range=(0, 255),
                seed=seed,
                name="random_brightness",
            ),
        ],
        name="training_data_augmentation",
    )


def _decode_and_resize_tf(
    path_tensor: tf.Tensor,
    img_size: Tuple[int, int] = IMG_SIZE,
    as_uint8: bool = False,
) -> tf.Tensor:
    """Decode and resize an image using native multithreaded TensorFlow ops.

    Handles JPEG, PNG, BMP, and GIF formats natively without Python GIL
    overhead. Returns RGB pixel values in [0, 255].
    """
    file_bytes = tf.io.read_file(path_tensor)
    image = tf.image.decode_image(file_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, img_size, method=tf.image.ResizeMethod.BILINEAR)
    if as_uint8:
        # Storing uint8 in optional disk cache uses 4x less disk space than float32
        image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
    else:
        image = tf.cast(image, tf.float32)
    image.set_shape([img_size[0], img_size[1], 3])
    return image


def build_tf_dataset(
    splits_df: pd.DataFrame,
    split_name: str,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    seed: int = SEED,
    cache_path: Optional[Path] = None,
    prefetch_buffer: int = PREFETCH_BUFFER,
) -> tf.data.Dataset:
    """Create a CPU-friendly tf.data.Dataset for 'train', 'validation', or 'test'.

    Uses native TensorFlow decoding/resizing and bounded prefetching to avoid
    excessive RAM usage. Never caches the full dataset in memory.

    - Training split:
        shuffle -> native TF load/resize (optional disk cache BEFORE augmentation)
        -> augmentation ([0, 255]) -> MobileNetV2 preprocess_input ([-1, 1])
        -> bounded prefetch.
    - Validation / test splits:
        native TF load/resize (optional disk cache)
        -> MobileNetV2 preprocess_input ([-1, 1])
        -> bounded prefetch. (No augmentation, no shuffle.)
    """
    if split_name not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid split_name '{split_name}'. Choose train, validation, or test.")

    subset_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
    if subset_df.empty:
        raise ValueError(f"No rows found for split '{split_name}'.")

    # Resolve absolute paths relative to PROJECT_ROOT
    paths = [str(PROJECT_ROOT / rel_path) for rel_path in subset_df["image_path"].tolist()]
    labels = subset_df["class_label"].to_numpy(dtype=np.int32)

    is_training = split_name == "train"
    use_disk_cache = cache_path is not None
    augmentation_layer = build_data_augmentation_layer(seed=seed) if is_training else None

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if is_training and not use_disk_cache:
        # Shuffling string paths uses minimal RAM and gives full-epoch randomness
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        lambda path_t, label_t: (
            _decode_and_resize_tf(path_t, img_size=img_size, as_uint8=use_disk_cache),
            label_t,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if use_disk_cache:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Cache decoded uint8 images on disk BEFORE augmentation & preprocess_input
        dataset = dataset.cache(str(cache_path))
        if is_training:
            # Bounded shuffle buffer after disk cache to keep RAM low
            dataset = dataset.shuffle(
                buffer_size=min(len(paths), 256),
                seed=seed,
                reshuffle_each_iteration=True,
            )
        dataset = dataset.map(
            lambda img, lbl: (tf.cast(img, tf.float32), lbl),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.batch(batch_size)

    if is_training:
        # Apply augmentation strictly on training batches in [0, 255]
        dataset = dataset.map(
            lambda imgs, lbls: (augmentation_layer(imgs, training=True), lbls),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # Apply MobileNetV2 preprocess_input ONCE (maps [0, 255] -> [-1, 1])
    dataset = dataset.map(
        lambda imgs, lbls: (preprocess_input(imgs), lbls),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.prefetch(prefetch_buffer)
    return dataset


def build_split_summary_df(
    splits_df: pd.DataFrame,
    class_names: List[str],
    class_weights: Dict[int, float],
) -> pd.DataFrame:
    """Create a class-wise summary table with split counts and class weights."""
    pivot = (
        splits_df.pivot_table(
            index=["class_label", "class_name"],
            columns="split",
            values="image_path",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
        .sort_values("class_label")
    )

    for col in ["train", "validation", "test"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["total_count"] = pivot["train"] + pivot["validation"] + pivot["test"]
    pivot["class_weight"] = pivot["class_label"].map(lambda idx: round(class_weights[int(idx)], 4))

    summary_df = pivot.rename(
        columns={
            "train": "train_count",
            "validation": "validation_count",
            "test": "test_count",
        }
    )[
        [
            "class_name",
            "class_label",
            "train_count",
            "validation_count",
            "test_count",
            "total_count",
            "class_weight",
        ]
    ]
    return summary_df


def save_outputs(
    splits_df: pd.DataFrame,
    split_summary_df: pd.DataFrame,
    class_names: List[str],
    class_weights: Dict[int, float],
) -> None:
    """Persist CSV reports and JSON artifacts to reports/ and models/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    splits_df.to_csv(SPLITS_CSV_PATH, index=False)
    split_summary_df.to_csv(SPLIT_SUMMARY_CSV_PATH, index=False)

    # Save class_names.json as an ordered list matching numeric label 0..N-1
    with CLASS_NAMES_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)

    # Save class_weights.json with both numeric index and class name details
    weights_payload = {
        str(idx): {
            "class_name": class_names[idx],
            "weight": round(weight, 6),
        }
        for idx, weight in sorted(class_weights.items())
    }
    with CLASS_WEIGHTS_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(weights_payload, file, indent=2)


def verify_pipeline_batch(splits_df: pd.DataFrame) -> None:
    """Smoke-test train and validation pipelines on one batch (no training)."""
    train_ds = build_tf_dataset(splits_df, split_name="train", batch_size=8, seed=SEED)
    val_ds = build_tf_dataset(splits_df, split_name="validation", batch_size=8, seed=SEED)

    train_images, train_labels = next(iter(train_ds))
    val_images, val_labels = next(iter(val_ds))

    # Also verify single-image OpenCV helper
    sample_rel_path = splits_df.iloc[0]["image_path"]
    sample_img = load_and_preprocess_image_cv2(PROJECT_ROOT / sample_rel_path)

    print("\nPipeline Verification (1 batch check — no training executed):")
    print(
        f"  Train batch (augmented) : shape={tuple(train_images.shape)}, "
        f"dtype={train_images.dtype.name}, "
        f"min={float(tf.reduce_min(train_images)):.4f}, "
        f"max={float(tf.reduce_max(train_images)):.4f}"
    )
    print(
        f"  Val batch (clean)       : shape={tuple(val_images.shape)}, "
        f"dtype={val_images.dtype.name}, "
        f"min={float(tf.reduce_min(val_images)):.4f}, "
        f"max={float(tf.reduce_max(val_images)):.4f}"
    )
    print(
        f"  Single OpenCV sample    : shape={sample_img.shape}, "
        f"dtype={sample_img.dtype.name}, "
        f"min={float(sample_img.min()):.4f}, "
        f"max={float(sample_img.max()):.4f}"
    )
    print(
        f"  Sample labels           : train={train_labels.numpy().tolist()}, "
        f"val={val_labels.numpy().tolist()}"
    )


def main() -> None:
    """Run the complete Phase 3 data preprocessing and splitting workflow."""
    print("=" * 72)
    print("PHASE 3: DATA PREPROCESSING AND STRATIFIED DATASET SPLITTING")
    print("=" * 72)

    try:
        # 1. Load image paths and labels from outer 15 class folders only
        df, class_names, excluded_folders, skipped_files = collect_image_paths_and_labels(
            DATASET_DIR
        )

        if excluded_folders:
            print("[INFO] Excluded nested duplicate folder(s):")
            for folder in excluded_folders:
                print(f"  - {folder}")

        if skipped_files:
            print(f"[INFO] Skipped unsupported non-image file(s): {len(skipped_files)}")
            for file_path in skipped_files:
                print(f"  - {file_path}")

        # 2. Stratified 70 / 15 / 15 split with overlap and coverage checks
        splits_df = create_stratified_splits(
            df=df,
            class_names=class_names,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
            seed=SEED,
        )

        # 3. Compute balanced class weights from TRAINING split only
        class_weights = calculate_class_weights(splits_df, num_classes=len(class_names))

        # 4. Build class-wise summary DataFrame
        split_summary_df = build_split_summary_df(splits_df, class_names, class_weights)

        # 5. Save CSV reports and JSON artifacts
        save_outputs(splits_df, split_summary_df, class_names, class_weights)

        # 6. Print actual results
        split_counts = splits_df["split"].value_counts()
        train_count = int(split_counts.get("train", 0))
        val_count = int(split_counts.get("validation", 0))
        test_count = int(split_counts.get("test", 0))
        total_count = len(splits_df)

        print("\nOverall Split Summary (random_state=42, zero overlap verified):")
        print(f"  Total images processed  : {total_count:,}")
        print(f"  Total classes           : {len(class_names)}")
        print(f"  Training images         : {train_count:,} ({train_count / total_count * 100:.2f}%)")
        print(f"  Validation images       : {val_count:,} ({val_count / total_count * 100:.2f}%)")
        print(f"  Testing images          : {test_count:,} ({test_count / total_count * 100:.2f}%)")
        print("  Path overlap check      : PASSED (0 overlapping paths)")
        print("  All classes in all sets : PASSED (15/15 in train, val, test)")

        print("\nClass-Wise Split Counts & Training Class Weights:")
        print(split_summary_df.to_string(index=False))

        # 7. Verify TensorFlow + OpenCV + augmentation + preprocess_input pipeline
        verify_pipeline_batch(splits_df)

        print("\nSaved Outputs:")
        print(f"  Dataset splits CSV      : {SPLITS_CSV_PATH}")
        print(f"  Split summary CSV       : {SPLIT_SUMMARY_CSV_PATH}")
        print(f"  Class weights JSON      : {CLASS_WEIGHTS_JSON_PATH}")
        print(f"  Class names JSON        : {CLASS_NAMES_JSON_PATH}")
        print("=" * 72)

    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] Unexpected error during preprocessing: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
