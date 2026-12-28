"""
Dataset Exploration Module (Phase 2)
------------------------------------
Explores the PlantVillage dataset placed in dataset/PlantVillage/ without
modifying, moving, or deleting any original images.

Tasks performed:
1. Verify that dataset/PlantVillage/ exists.
2. Identify all class folders (and warn about any nested wrapper/duplicate folders).
3. Count supported images per class and total images.
4. Report supported image formats actually found in the dataset.
5. Check every image for corruption or unreadability using OpenCV.
6. Identify empty class folders (and any unexpected non-image files).
7. Save a CSV summary to reports/dataset_summary.csv.
8. Save a bar chart of class distribution to outputs/class_distribution.png.
9. Print a clear summary report to the terminal.
"""

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Project paths (resolved dynamically from this file's location)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "PlantVillage"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SUMMARY_CSV_PATH = REPORTS_DIR / "dataset_summary.csv"
DISTRIBUTION_CHART_PATH = OUTPUTS_DIR / "class_distribution.png"

# Supported image extensions (lowercase for case-insensitive matching)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def verify_dataset_directory(dataset_dir: Path) -> None:
    """Verify that the dataset directory exists and is a folder.

    Raises:
        FileNotFoundError: If dataset_dir does not exist.
        NotADirectoryError: If dataset_dir is not a directory.
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}\n"
            "Please place the PlantVillage dataset inside dataset/PlantVillage/."
        )
    if not dataset_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, but found a file: {dataset_dir}"
        )


def identify_class_folders(dataset_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Identify valid class folders and detect nested wrapper/duplicate folders.

    Some Kaggle archives extract a nested copy of the dataset root folder
    (e.g., dataset/PlantVillage/PlantVillage/<class_folders>). This function
    flags such wrapper directories so they are not treated as an empty class
    or double-counted.

    Returns:
        Tuple of (class_folders, nested_wrapper_folders).
    """
    subdirs = sorted(
        (item for item in dataset_dir.iterdir() if item.is_dir()),
        key=lambda p: p.name.lower(),
    )
    subdir_names = {d.name for d in subdirs}

    class_folders: List[Path] = []
    nested_wrapper_folders: List[Path] = []

    for folder in subdirs:
        child_dirs = [child for child in folder.iterdir() if child.is_dir()]
        child_files = [child for child in folder.iterdir() if child.is_file()]

        # A folder containing no direct files and subdirectories whose names
        # overlap with sibling class folders (or match the dataset root name)
        # is a nested wrapper/duplicate directory, not a disease class.
        has_matching_siblings = any(
            child.name in subdir_names and child.name != folder.name
            for child in child_dirs
        )
        if not child_files and child_dirs and (
            has_matching_siblings or folder.name.lower() == dataset_dir.name.lower()
        ):
            nested_wrapper_folders.append(folder)
        else:
            class_folders.append(folder)

    return class_folders, nested_wrapper_folders


def is_image_readable_cv2(image_path: Path) -> bool:
    """Check whether an image file can be decoded properly with OpenCV.

    Returns:
        True if readable and non-empty, False otherwise.
    """
    try:
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        return image is not None and image.size > 0
    except cv2.error:
        return False
    except OSError:
        return False


def analyze_dataset(
    dataset_dir: Path = DATASET_DIR,
) -> Tuple[pd.DataFrame, Dict]:
    """Scan all class folders and gather real dataset statistics."""
    verify_dataset_directory(dataset_dir)
    class_folders, nested_wrapper_folders = identify_class_folders(dataset_dir)

    if not class_folders:
        raise ValueError(f"No class folders found inside: {dataset_dir}")

    # Track direct non-directory files at dataset root (if any)
    root_files = [p for p in dataset_dir.iterdir() if p.is_file()]

    records: List[Dict] = []
    format_counter: Counter = Counter()
    corrupted_paths: List[Path] = []
    unsupported_files: List[Path] = []
    empty_folders: List[str] = []
    nested_subfolders_in_classes: List[Path] = []

    total_classes = len(class_folders)
    print(f"Scanning {total_classes} class folders in: {dataset_dir}")
    print("Validating image readability with OpenCV (this may take a moment)...\n")

    for idx, folder in enumerate(class_folders, start=1):
        files = sorted(item for item in folder.iterdir() if item.is_file())
        subfolders = [item for item in folder.iterdir() if item.is_dir()]
        nested_subfolders_in_classes.extend(subfolders)

        class_formats: Counter = Counter()
        valid_count = 0
        corrupted_count = 0
        unsupported_count = 0

        for file_path in files:
            ext = file_path.suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                class_formats[ext] += 1
                format_counter[ext] += 1
                if is_image_readable_cv2(file_path):
                    valid_count += 1
                else:
                    corrupted_count += 1
                    corrupted_paths.append(file_path)
            else:
                unsupported_count += 1
                unsupported_files.append(file_path)

        total_supported = valid_count + corrupted_count
        is_empty = len(files) == 0 and len(subfolders) == 0
        if is_empty:
            empty_folders.append(folder.name)

        records.append(
            {
                "class_name": folder.name,
                "image_count": total_supported,
                "valid_images": valid_count,
                "corrupted_images": corrupted_count,
                "unsupported_files": unsupported_count,
                "formats": ", ".join(sorted(class_formats.keys())) if class_formats else "None",
                "is_empty": is_empty,
            }
        )
        print(
            f"  [{idx:>2}/{total_classes}] {folder.name:<45} "
            f"images={total_supported:>5}  valid={valid_count:>5}  corrupted={corrupted_count}"
        )

    summary_df = pd.DataFrame(records)
    total_images = int(summary_df["image_count"].sum())
    if total_images > 0:
        summary_df["percentage"] = (summary_df["image_count"] / total_images * 100).round(2)
    else:
        summary_df["percentage"] = 0.0

    # Reorder columns for readability
    summary_df = summary_df[
        [
            "class_name",
            "image_count",
            "valid_images",
            "corrupted_images",
            "percentage",
            "formats",
            "unsupported_files",
            "is_empty",
        ]
    ]

    metadata = {
        "dataset_dir": dataset_dir,
        "total_classes": total_classes,
        "total_images": total_images,
        "total_valid_images": int(summary_df["valid_images"].sum()),
        "total_corrupted_images": len(corrupted_paths),
        "corrupted_paths": corrupted_paths,
        "format_counts": dict(sorted(format_counter.items())),
        "unsupported_files": unsupported_files,
        "empty_folders": empty_folders,
        "nested_wrapper_folders": nested_wrapper_folders,
        "nested_subfolders_in_classes": nested_subfolders_in_classes,
        "root_files": root_files,
    }
    return summary_df, metadata


def save_summary_csv(summary_df: pd.DataFrame, csv_path: Path = SUMMARY_CSV_PATH) -> None:
    """Save class counts and image health stats to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(csv_path, index=False)


def save_class_distribution_chart(
    summary_df: pd.DataFrame,
    chart_path: Path = DISTRIBUTION_CHART_PATH,
) -> None:
    """Generate and save a horizontal bar chart of class image counts."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort ascending so the largest class appears at the top of the horizontal chart
    plot_df = summary_df.sort_values("image_count", ascending=True)
    total_images = int(plot_df["image_count"].sum())
    num_classes = len(plot_df)

    fig_height = max(6.5, num_classes * 0.45 + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    bars = ax.barh(
        plot_df["class_name"],
        plot_df["image_count"],
        color="#2E7D32",
        edgecolor="#1B5E20",
        height=0.72,
    )

    # Add exact count labels at the end of each bar
    max_count = int(plot_df["image_count"].max()) if num_classes > 0 else 1
    ax.set_xlim(0, max_count * 1.13)
    for bar, count in zip(bars, plot_df["image_count"]):
        ax.text(
            bar.get_width() + max_count * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count):,}",
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )

    ax.set_title(
        f"PlantVillage Dataset — Class Distribution\n"
        f"({num_classes} classes, {total_images:,} total images)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Number of Images", fontsize=11, labelpad=8)
    ax.set_ylabel("Class Name", fontsize=11, labelpad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(summary_df: pd.DataFrame, metadata: Dict) -> None:
    """Print a clear, human-readable dataset exploration summary."""
    print("\n" + "=" * 68)
    print("DATASET EXPLORATION SUMMARY")
    print("=" * 68)
    print(f"Dataset directory       : {metadata['dataset_dir']}")
    print(f"Total class folders     : {metadata['total_classes']}")
    print(f"Total supported images  : {metadata['total_images']:,}")
    print(f"Valid (readable) images : {metadata['total_valid_images']:,}")
    print(f"Corrupted images        : {metadata['total_corrupted_images']:,}")
    print(f"Unsupported files       : {len(metadata['unsupported_files']):,}")
    print(f"Empty class folders     : {len(metadata['empty_folders'])}")

    if metadata["format_counts"]:
        fmt_str = ", ".join(
            f"{ext} ({count:,})" for ext, count in metadata["format_counts"].items()
        )
        print(f"Image formats found     : {fmt_str}")
    else:
        print("Image formats found     : None")

    # Class balance statistics
    if not summary_df.empty and metadata["total_images"] > 0:
        min_row = summary_df.loc[summary_df["image_count"].idxmin()]
        max_row = summary_df.loc[summary_df["image_count"].idxmax()]
        mean_count = summary_df["image_count"].mean()
        ratio = (
            max_row["image_count"] / min_row["image_count"]
            if min_row["image_count"] > 0
            else float("inf")
        )
        print("\nClass Balance:")
        print(f"  Smallest class        : {min_row['class_name']} ({int(min_row['image_count']):,} images)")
        print(f"  Largest class         : {max_row['class_name']} ({int(max_row['image_count']):,} images)")
        print(f"  Average per class     : {mean_count:,.1f} images")
        print(f"  Max / Min ratio       : {ratio:.2f}x")

    # Warnings / anomalies
    if metadata["nested_wrapper_folders"]:
        print("\n[WARNING] Nested wrapper/duplicate folder(s) detected and EXCLUDED from counts:")
        for folder in metadata["nested_wrapper_folders"]:
            print(f"  - {folder}")
        print(
            "  Tip: Keep only one copy before splitting/training in later phases "
            "to avoid accidental data leakage or duplicate loading."
        )

    if metadata["empty_folders"]:
        print("\n[WARNING] Empty folders detected:")
        for folder_name in metadata["empty_folders"]:
            print(f"  - {folder_name}")

    if metadata["corrupted_paths"]:
        print("\n[WARNING] Corrupted or unreadable image(s):")
        for path in metadata["corrupted_paths"][:25]:
            print(f"  - {path}")
        if len(metadata["corrupted_paths"]) > 25:
            print(f"  ... and {len(metadata['corrupted_paths']) - 25} more.")

    if metadata["unsupported_files"]:
        print("\n[INFO] Unsupported file(s) found inside class folders:")
        for path in metadata["unsupported_files"][:20]:
            print(f"  - {path}")
        if len(metadata["unsupported_files"]) > 20:
            print(f"  ... and {len(metadata['unsupported_files']) - 20} more.")

    if metadata["root_files"]:
        print(f"\n[INFO] Direct file(s) at dataset root: {len(metadata['root_files'])}")
        for path in metadata["root_files"][:10]:
            print(f"  - {path.name}")

    if metadata["nested_subfolders_in_classes"]:
        print(
            f"\n[WARNING] Unexpected subfolders inside class folders: "
            f"{len(metadata['nested_subfolders_in_classes'])}"
        )

    print("\nSaved Outputs:")
    print(f"  CSV Summary           : {SUMMARY_CSV_PATH}")
    print(f"  Distribution Chart    : {DISTRIBUTION_CHART_PATH}")
    print("=" * 68)


def main() -> None:
    """Run the Phase 2 dataset exploration workflow."""
    try:
        summary_df, metadata = analyze_dataset(DATASET_DIR)
        save_summary_csv(summary_df, SUMMARY_CSV_PATH)
        save_class_distribution_chart(summary_df, DISTRIBUTION_CHART_PATH)
        print_summary(summary_df, metadata)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:  # pragma: no cover - defensive runtime message
        print(f"[ERROR] Unexpected error during dataset exploration: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
