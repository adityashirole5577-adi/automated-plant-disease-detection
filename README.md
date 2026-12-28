<div align="center">

# 🌿 Automated Plant Disease Detection
### Deep Learning · MobileNetV2 · Grad-CAM · Streamlit

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.1-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B.svg)](https://streamlit.io/)
[![Model](https://img.shields.io/badge/Model-MobileNetV2-green.svg)](https://keras.io/api/applications/mobilenet/)
[![License](https://img.shields.io/badge/License-Add%20your%20license-lightgrey.svg)](#license)

**An end-to-end deep learning application that classifies plant leaf images into 15 disease/healthy categories, explains predictions with Grad-CAM, and serves results through a cloud-deployed Streamlit app.**

[🚀 Try the Live App](https://automated-plant-disease-detection-9uthdu4eazappfjwf9bykrn.streamlit.app/) · [📓 Project Notebook](Plant_Disease_Detection_Project_Walkthrough.ipynb) · [💻 GitHub Repository](https://github.com/adityashirole5577-adi/automated-plant-disease-detection)

</div>

---

## 📌 Project at a Glance

| Item | Details |
|---|---|
| Problem | Multi-class plant leaf disease classification |
| Dataset | 15-class subset of PlantVillage |
| Valid images | 20,638 |
| Model | ImageNet-pretrained MobileNetV2 |
| Input size | 160 × 160 RGB |
| Training approach | Transfer learning, frozen backbone baseline |
| Test accuracy | **81.14%** |
| Macro F1-score | **78.55%** |
| Explainability | Grad-CAM heatmap and overlay |
| User interface | Streamlit |
| Deployment | Streamlit Community Cloud |

## 🚀 Live Demo

**[Open the deployed application](https://automated-plant-disease-detection-9uthdu4eazappfjwf9bykrn.streamlit.app/)**

Upload a JPG, JPEG, or PNG image of a supported plant leaf. The application returns:
- The most likely class and its confidence score.
- The top three predicted classes.
- Grad-CAM heatmap and overlay to visualize influential image regions.
- General informational care notes for the predicted category.

> **Demo note:** A model prediction is a screening estimate, not a confirmed diagnosis. Results can be incorrect, especially for field images that differ from the training dataset.

## 🎯 Problem Statement

Plant diseases can negatively affect crop health, yield, and quality. Identifying symptoms manually can be time-consuming and depends on access to relevant agricultural expertise.

This project explores how deep learning and computer vision can classify visible patterns in leaf images. It combines a lightweight transfer-learning model with an explainability visualization and a simple web interface.

### Objectives
1. Prepare and audit a multi-class plant leaf image dataset.
2. Build a computationally efficient image classifier using MobileNetV2.
3. Evaluate the model on a held-out test set.
4. Explain predictions visually using Grad-CAM.
5. Deploy an accessible image-prediction application to the cloud.

## 🧠 Model and Methodology

### MobileNetV2 Transfer Learning

MobileNetV2 is used as the pretrained feature extractor. Its ImageNet weights provide reusable visual features, while a custom classification head maps extracted features to the 15 project classes.

**Architecture**
```text
Input image (160 × 160 × 3)
          │
          ▼
MobileNetV2 backbone (ImageNet weights, frozen)
          │
          ▼
Global Average Pooling
          │
          ▼
Dropout (0.30)
          │
          ▼
Dense layer (15 units, Softmax)
          │
          ▼
15-class prediction
```

### Training configuration

| Parameter | Configuration |
|---|---|
| Backbone | MobileNetV2 |
| Pretrained weights | ImageNet |
| Input dimensions | 160 × 160 × 3 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Loss | Sparse categorical cross-entropy |
| Batch size | 16 |
| Epochs | 6 |
| Training subset | 3,611 images (25% of training split) |
| Best checkpoint | Epoch 5 |
| Regularization | Dropout 0.30 |
| Class imbalance | Balanced class weights |
| Augmentation | Horizontal flip, rotation, zoom, brightness |

The development environment was CPU-only, so a subset of the training split was used to keep the baseline experiment manageable. The full validation and test splits were retained.

## 📊 Dataset and Preprocessing

The project uses a 15-class subset of the PlantVillage dataset covering pepper bell, potato, and tomato leaf categories.

| Dataset detail | Value |
|---|---:|
| Valid images | 20,638 |
| Number of classes | 15 |
| Training split | 14,446 (70%) |
| Validation split | 3,096 (15%) |
| Test split | 3,096 (15%) |
| Training subset used | 3,611 |

### Data quality and split safeguards
- A duplicate nested dataset directory was excluded.
- One unsupported non-image file was skipped.
- Stratified splitting used `random_state=42`.
- A zero-path-overlap check was used to prevent the same image from appearing across splits.
- The test split was kept separate from training and validation and used for final evaluation.

### Preprocessing
1. Read each image and convert it to RGB.
2. Resize to 160 × 160 pixels.
3. Apply `mobilenet_v2.preprocess_input` to scale pixel values as expected by MobileNetV2.
4. Apply augmentation only to training data.

**Class imbalance matters:** the recorded largest class had 3,208 images while the smallest had 152 images (about 21.11× difference). Balanced class weights were used during baseline training. Macro and weighted metrics are both reported to provide a more complete view of performance.

## 📈 Evaluation Results

The final checkpoint was evaluated on all **3,096 held-out test images**. It correctly classified 2,512 images and misclassified 584.

| Metric | Result |
|---|---:|
| Best validation accuracy (epoch 5) | 83.04% |
| Test accuracy | **81.14%** |
| Macro precision | 79.56% |
| Macro recall | 80.58% |
| Macro F1-score | **78.55%** |
| Weighted precision | 82.69% |
| Weighted recall | 81.14% |
| Weighted F1-score | 80.85% |

### Why report macro and weighted F1?
- **Macro F1** calculates the F1-score for each class and averages them equally. It helps reveal performance on smaller classes.
- **Weighted F1** averages class F1-scores according to their support, so larger classes contribute more.

Accuracy alone can hide weaker results for less-represented categories. Review the class-level report and confusion matrix before drawing conclusions.

### Generated outputs

The repository contains evaluation artifacts such as:
- `outputs/class_distribution.png`
- `outputs/training_curves.png`
- `outputs/confusion_matrix.png`
- `outputs/gradcam/`
- `reports/test_metrics.json`
- `reports/classification_report.csv`
- `reports/confusion_matrix.csv`

## 🔍 Explainability with Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) creates a coarse heatmap showing image regions that influenced a selected class score.

The application presents:
- **Original image** — the uploaded leaf image.
- **Heatmap** — model activation visualization.
- **Overlay** — heatmap blended with the original image.

Warm colors generally indicate regions with stronger influence on the selected prediction. Grad-CAM does not prove that a highlighted region is diseased or that the prediction is biologically correct.

## 🖥️ Application Features

- JPG, JPEG, and PNG image upload.
- Input validation and user-friendly error handling.
- Cached model loading using Streamlit resource caching.
- Consistent RGB conversion, resizing, and MobileNetV2 preprocessing.
- Primary prediction with confidence percentage.
- Top-three prediction ranking.
- Grad-CAM heatmap and overlay.
- General informational care notes for all 15 supported classes.
- Clear educational-use disclaimer.

## 🗂️ Repository Structure

```text
automated-plant-disease-detection/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   └── .gitkeep                 # Dataset is not committed
│
├── models/
│   ├── plant_disease_mobilenetv2_160_baseline.keras
│   └── class_names.json
│
├── outputs/
│   ├── class_distribution.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── gradcam/
│
├── reports/
│   ├── test_metrics.json
│   ├── classification_report.csv
│   └── confusion_matrix.csv
│
├── src/
│   ├── explore_dataset.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── Plant_Disease_Detection_Project_Walkthrough.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

The raw image dataset and local virtual environment are intentionally excluded from GitHub. The trained model and class mapping are included so the application can perform inference without downloading the training dataset.

## ⚙️ Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/adityashirole5577-adi/automated-plant-disease-detection.git
cd automated-plant-disease-detection
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Use Python 3.11 for the tested TensorFlow 2.19 environment.

### 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Streamlit application
```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

> The inference application uses the committed model and class mapping. The original PlantVillage dataset is not required just to run predictions.

## ☁️ Cloud Deployment

The application is deployed on **Streamlit Community Cloud** and connected to this GitHub repository.

- Repository: `adityashirole5577-adi/automated-plant-disease-detection`
- Branch: `main`
- Main file: `app/streamlit_app.py`
- Python runtime: `3.11`

[Launch the live application](https://automated-plant-disease-detection-9uthdu4eazappfjwf9bykrn.streamlit.app/)

TensorFlow wheels are Python-version-specific. The deployed runtime must remain compatible with the TensorFlow version specified in `requirements.txt`.

## 🔁 Reproduce Training and Evaluation

To reproduce the experiments, first obtain the PlantVillage dataset and place the selected class folders under `dataset/PlantVillage/`. The dataset is not included in this repository.

Run from the repository root:

```bash
# Phase 2: Dataset exploration
python src/explore_dataset.py

# Phase 3: Preprocessing and stratified splitting
python src/data_preprocessing.py

# Phase 4: Train the MobileNetV2 baseline
python src/train_model.py --model-path models/plant_disease_mobilenetv2_160_baseline.keras

# Phase 5: Evaluate and generate Grad-CAM
python src/evaluate_model.py
```

Training can take a considerable amount of time on CPU. The saved model is already available for app inference, so retraining is optional.

## 🧪 Project Notebook

The companion notebook provides a guided walkthrough of:
- Problem statement and project objectives.
- Dataset audit and class distribution.
- Preprocessing and split strategy.
- MobileNetV2 architecture and training setup.
- Training curves and test metrics.
- Confusion matrix and class-level performance.
- Grad-CAM examples.
- Optional single-image inference.
- Streamlit deployment, limitations, and future improvements.

[Open the notebook](Plant_Disease_Detection_Project_Walkthrough.ipynb)

## ⚠️ Limitations and Responsible Use

- The model recognizes only the 15 categories represented in its training data.
- PlantVillage images are relatively controlled; field images can differ in lighting, background, camera quality, leaf orientation, and disease severity.
- The baseline used only 25% of the available training split because the development environment was CPU-only.
- Test accuracy is 81.14%, so incorrect predictions are expected.
- Confidence scores should not be interpreted as calibrated certainty.
- Grad-CAM is an explanation aid, not proof of disease.
- Care notes are general educational information, not treatment prescriptions.

**This application is for educational and informational purposes only. It is not professional agricultural or agronomic advice. Consult a qualified local agricultural extension specialist or plant pathologist before taking treatment action.**

## 🔮 Future Improvements

- Train and validate on diverse real-world field images.
- Expand supported crops and disease categories.
- Compare MobileNetV2 with EfficientNet and other efficient architectures.
- Explore fine-tuning and stronger imbalance-handling methods.
- Evaluate probability calibration and confidence thresholds.
- Add expert-reviewed feedback and model monitoring.
- Test on an independent dataset collected outside PlantVillage.

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Deep learning | TensorFlow, Keras |
| Model | MobileNetV2 |
| Image processing | OpenCV, Pillow |
| Data handling | NumPy, Pandas |
| Evaluation | scikit-learn |
| Visualization | Matplotlib |
| Explainability | Grad-CAM |
| Web application | Streamlit |
| Version control | Git, GitHub |
| Cloud deployment | Streamlit Community Cloud |

## 📚 References

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
- [MobileNetV2 paper](https://arxiv.org/abs/1801.04381)
- [TensorFlow Keras MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
- [Grad-CAM paper](https://arxiv.org/abs/1610.02391)
- [Streamlit documentation](https://docs.streamlit.io/)

## License

No license has been specified for this repository yet. Add a `LICENSE` file before presenting the project as open source. Until then, reuse and redistribution permissions are not explicitly granted.

---

<div align="center">

**Built as an end-to-end learning project in deep learning, computer vision, explainable AI, and cloud deployment.**

[Live Demo](https://automated-plant-disease-detection-9uthdu4eazappfjwf9bykrn.streamlit.app/) · [GitHub](https://github.com/adityashirole5577-adi/automated-plant-disease-detection)

</div>
