# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

An end-to-end computer vision project that detects and classifies plant leaf diseases across **15 PlantVillage classes** using transfer learning with **MobileNetV2**, explains predictions with **Grad-CAM**, and serves an interactive **Streamlit** web application ready for cloud deployment.

---

## Problem Statement

Crop diseases can severely reduce agricultural yield and quality when left undetected. Manual visual inspection is slow, subjective, and often unavailable to smallholders. This project automates leaf-based disease classification using a lightweight deep learning model suitable for low-resource hardware and web deployment.

---

## Project Overview & Status

- [x] **Phase 1:** Project Setup & Folder Structure
- [x] **Phase 2:** Dataset Collection & Exploratory Data Analysis
- [x] **Phase 3:** Preprocessing, Stratified Splitting & Class Weights
- [x] **Phase 4:** CPU-Optimized MobileNetV2 Baseline Training
- [x] **Phase 5:** Untouched Test Set Evaluation & Grad-CAM Visualizations
- [x] **Phase 6:** Interactive Streamlit Web Application
- [ ] **Phase 7:** Cloud Deployment *(next step)*

> **Disclaimer:** Predictions and care notes produced by this application are strictly informational and educational — they are **not** professional agricultural or agronomic advice.

---

## Dataset Details

- **Dataset:** PlantVillage (pepper bell, potato, and tomato leaf classes)
- **Total classes:** `15`
- **Total valid images:** `20,638` (`0` corrupted, `0` empty folders)
- **Image formats:** `.jpg` (`20,636`), `.jpeg` (`1`), `.png` (`1`)
- **Data quality notes handled:**
  - Excluded the duplicate nested folder `dataset/PlantVillage/PlantVillage/` to prevent leakage.
  - Skipped `1` unsupported non-image file (`Tomato__Tomato_YellowLeaf__Curl_Virus/svn-r6Yb5c`).
  - Addressed the `21.11×` class imbalance (`Potato___healthy`: `152` vs. `Tomato__Tomato_YellowLeaf__Curl_Virus`: `3,208`) with stratified splitting and balanced class weights.
- **Stratified split (`random_state=42`, zero path overlap):**
  - Training split: `14,446` images (`70%`) — baseline trained on a stratified `25%` subset (`3,611` images, all 15 classes represented)
  - Validation split: `3,096` images (`15%`, full set used)
  - Test split: `3,096` images (`15%`, strictly held out until Phase 5 evaluation)

---

## Model Architecture & Training Configuration

- **Backbone:** `MobileNetV2` (`weights="imagenet"`, `include_top=False`, frozen during baseline stage)
- **Input shape:** `(160, 160, 3)` RGB preprocessed once with `mobilenet_v2.preprocess_input` (`[-1, 1]`)
- **Classification head:**
  - `GlobalAveragePooling2D`
  - `Dropout(0.30)`
  - `Dense(15, activation="softmax")` (`19,215` trainable parameters)
- **Optimizer & Loss:** `Adam(lr=5e-4)`, `sparse_categorical_crossentropy`, balanced training class weights
- **Augmentation (training only):** Random horizontal flip, rotation (`0.08`), zoom (`0.10`), brightness (`0.10`) applied before `preprocess_input`
- **Saved model:** `models/plant_disease_mobilenetv2_160_baseline.keras` (`~9.4 MB`)
- **Training runtime:** `6` epochs on CPU (`batch_size=16`, `2,657.21 s` total); best checkpoint at **epoch 5**

---

## Evaluation Results (Untouched Test Set)

Evaluated on all **`3,096`** held-out test images (`2,512` correct, `584` incorrect, no augmentation):

| Metric | Value |
| --- | ---: |
| **Best Validation Accuracy (Epoch 5)** | **83.04%** *(val loss: `0.5298`)* |
| **Test Accuracy** | **81.14%** |
| **Macro Precision / Recall / F1** | `0.7956` / `0.8058` / `0.7855` |
| **Weighted Precision / Recall / F1** | `0.8269` / `0.8114` / `0.8085` |

### Key Visualizations & Reports
- Class distribution: `outputs/class_distribution.png`
- Training curves: `outputs/training_curves.png`
- Confusion matrix: `outputs/confusion_matrix.png` & `reports/confusion_matrix.csv`
- Grad-CAM examples: `outputs/gradcam/`
- Full metrics & reports: `reports/test_metrics.json`, `reports/classification_report.csv`, `reports/classification_report.json`

---

## Streamlit Web Application Features

- Upload **JPG**, **JPEG**, or **PNG** leaf images with graceful validation and error handling
- Loads `models/plant_disease_mobilenetv2_160_baseline.keras` and `models/class_names.json` **once per session** (`@st.cache_resource`) using project-relative paths
- Applies the exact training preprocessing pipeline (RGB → `160×160` → MobileNetV2 `preprocess_input` once)
- Displays the **primary prediction**, **confidence percentage**, and **top-3 predictions**
- Generates side-by-side **Grad-CAM** explanations (`Original` | `Heatmap` | `Overlay`) with a sidebar toggle
- Provides general informational care notes for all 15 classes with a clear non-advisory disclaimer
- Never modifies the model or accesses the test dataset during app execution

---

## Technology Stack

| Category | Libraries / Tools |
| --- | --- |
| Language | Python `3.11` |
| Deep Learning | TensorFlow / Keras (`MobileNetV2`) |
| Image Processing | OpenCV (`opencv-python-headless`), Pillow |
| Data & Metrics | NumPy, Pandas, scikit-learn |
| Visualization | Matplotlib |
| Web App & Deployment | Streamlit |

---

## Project Structure

```text
Automated_Plant_Disease_Detection/
├── app/
│   └── streamlit_app.py                  # Interactive Streamlit web application
├── models/
│   ├── plant_disease_mobilenetv2_160_baseline.keras  # Deployed trained model
│   └── class_names.json                  # Ordered 15-class label mapping
├── src/
│   ├── explore_dataset.py                # Phase 2 EDA & corruption check
│   ├── data_preprocessing.py             # Phase 3 preprocessing & stratified splitting
│   ├── train_model.py                    # Phase 4 MobileNetV2 training pipeline
│   └── evaluate_model.py                 # Phase 5 test evaluation & Grad-CAM
├── outputs/                              # EDA, training curves, confusion matrix, Grad-CAM
├── reports/                              # Evaluation CSV/JSON summaries
├── dataset/                              # Excluded from Git (.gitkeep only)
├── requirements.txt                      # Python dependencies
├── README.md                             # Project documentation
└── .gitignore                            # Git ignore rules
```

---

## Run Locally

### 1. Clone and create a virtual environment

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd Automated_Plant_Disease_Detection
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Deploy to Streamlit Community Cloud

1. Push this repository to **GitHub** (ensure `.venv/`, `dataset/`, and `.tf_cache/` are excluded by `.gitignore`, and that `models/plant_disease_mobilenetv2_160_baseline.keras` and `models/class_names.json` are committed).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Select your GitHub repository and branch (`main`).
4. Set **Main file path** to:
   ```text
   app/streamlit_app.py
   ```
5. Under **Advanced settings**, choose **Python 3.11** for smooth compatibility with TensorFlow `2.19`.
6. Click **Deploy** and wait for `requirements.txt` dependencies to install.

> `requirements.txt` uses `opencv-python-headless` to avoid missing `libGL` system library errors on Linux cloud containers.

---

## Reproducing the Training & Evaluation Pipeline

After placing the PlantVillage dataset in `dataset/PlantVillage/`:

```bash
# Phase 2: Dataset exploration
python src/explore_dataset.py

# Phase 3: Stratified splits & class weights (creates reports/dataset_splits.csv)
python src/data_preprocessing.py

# Phase 4: CPU-optimized baseline training (160x160, batch=16, 25% subset, 6 epochs)
python src/train_model.py --model-path models/plant_disease_mobilenetv2_160_baseline.keras

# Phase 5: Evaluate on untouched test split & generate Grad-CAM images
python src/evaluate_model.py
```
