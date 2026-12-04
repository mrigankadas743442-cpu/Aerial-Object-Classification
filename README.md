<div align="center">

# 🛰️ Aerial Object Classification System

### Deep Learning-Based Bird and Drone Image Classification

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.12.4-red?logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Community%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/mrigankadas743442-cpu/Aerial-Object-Classification)
[![Status](https://img.shields.io/badge/Status-Deployed-success)](https://aerial-object-classification743442.streamlit.app/)

**[🚀 Launch Live Application](https://aerial-object-classification743442.streamlit.app/)**
&nbsp; | &nbsp;
**[📂 View Source Code](https://github.com/mrigankadas743442-cpu/Aerial-Object-Classification)**

</div>

---

## 📌 Project Overview

The **Aerial Object Classification System** is a deep learning application that classifies aerial images into two categories: **Bird** and **Drone**.

The project implements and compares three image-classification architectures:

- **Custom CNN** — a convolutional neural network designed for this binary classification task.
- **MobileNetV2** — a lightweight, transfer-learning-based architecture.
- **ResNet50** — a deep residual network selected as the primary model based on its recorded test-set performance.

A Streamlit web interface allows users to upload an image or capture one through a camera input, run the trained models, and view their predictions and confidence scores.

> **Task scope:** This is an image-classification project. It predicts a class for the supplied image; it does not perform object localization or draw detection bounding boxes.

## 🎯 Problem Statement

Birds and drones can appear visually similar in aerial environments. Manual identification can be time-consuming and inconsistent, particularly when images vary in scale, viewpoint, lighting, and background.

This project addresses the problem by developing an automated image-classification workflow that distinguishes between birds and drones using deep learning. It also compares multiple model architectures and exposes the trained classifiers through an accessible web application.

## ✨ Key Features

- Binary image classification: **Bird** or **Drone**.
- Three trained models: Custom CNN, MobileNetV2, and ResNet50.
- Image upload support for JPG, JPEG, and PNG files.
- Camera capture through Streamlit's camera input.
- Side-by-side model prediction and confidence comparison.
- Primary result highlighted using ResNet50.
- Model performance dashboard with evaluation metrics and accuracy chart.
- Web deployment through Streamlit Community Cloud.

## 🧠 Model Performance

The following metrics are from the project's recorded evaluation on a **215-image held-out test set**.

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-score | Test Loss |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 82.79% | 82.81% | 82.79% | 82.80% | 0.3535 |
| MobileNetV2 | 97.67% | 97.68% | 97.67% | 97.68% | 0.0550 |
| **ResNet50** | **99.53%** | **99.54%** | **99.53%** | **99.54%** | **0.0192** |

**Selected primary model: ResNet50**, based on the highest recorded test accuracy and weighted F1-score.

### Confusion Matrix Results

Rows represent actual classes and columns represent predicted classes. Class order: **Bird, Drone**.

| Model | Bird → Bird | Bird → Drone | Drone → Bird | Drone → Drone |
|---|---:|---:|---:|---:|
| Custom CNN | 102 | 19 | 18 | 76 |
| MobileNetV2 | 118 | 3 | 2 | 92 |
| ResNet50 | 120 | 1 | 0 | 94 |

### Important Evaluation Note

The reported scores describe performance on the available 215-image test set. They should not be interpreted as a guarantee of performance on all unseen or real-world aerial imagery. Further validation on larger and more diverse datasets is recommended.

## 🖥️ Application Screenshots

### 1. Home Dashboard

![Home dashboard](assets/home.png)

### 2. Image Upload

![Image upload page](assets/classification_upload.png)

### 3. Uploaded Image Preview

![Image preview](assets/image_preview.png)

### 4. Classification Result

![ResNet50 prediction result](assets/prediction_result.png)

## 📊 Training and Evaluation Visualizations

### Custom CNN

![Custom CNN training and validation curves](assets/custom_cnn_training_curves.png)

![Custom CNN confusion matrix](assets/custom_cnn_confusion_matrix.png)

### MobileNetV2

![MobileNetV2 training and validation curves](assets/mobilenetv2_training_curves.png)

![MobileNetV2 confusion matrix](assets/mobilenetv2_confusion_matrix.png)

### ResNet50

![ResNet50 training and validation curves](assets/resnet50_training_curves.png)

![ResNet50 confusion matrix](assets/resnet50_confusion_matrix.png)

## ⚙️ Technology Stack

| Area | Tools / Libraries |
|---|---|
| Programming language | Python |
| Deep learning framework | TensorFlow, Keras |
| Architectures | Custom CNN, MobileNetV2, ResNet50 |
| Image processing | Pillow, NumPy |
| Data handling | Pandas |
| Web application | Streamlit |
| Development environment | Visual Studio Code |
| Version control | Git, GitHub |
| Large model files | Git LFS |
| Deployment | Streamlit Community Cloud |

## 🔄 Project Workflow

```text
Aerial Image Dataset
        │
        ▼
Image Preprocessing
(RGB • 224 × 224 • Normalization)
        │
        ▼
Model Training and Evaluation
        │
        ├── Custom CNN
        ├── MobileNetV2
        └── ResNet50
                │
                ▼
       Model Performance Comparison
                │
                ▼
       Select ResNet50 as Primary Model
                │
                ▼
       Streamlit Web Application
                │
        ┌───────┴────────┐
        ▼                ▼
    Image Upload     Camera Capture
        └───────┬────────┘
                ▼
        Model Predictions
                │
                ▼
       Bird / Drone Classification
```

## 🗂️ Project Structure

```text
Aerial_Object_Classification/
│
├── app.py
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── models/
│   ├── best_custom_cnn.keras
│   ├── best_custom_cnn_compatible.keras
│   ├── best_mobilenetv2.keras
│   ├── best_mobilenetv2_compatible.keras
│   ├── best_resnet50.keras
│   └── best_resnet50_compatible.keras
│
└── README.md
```

The compatibility-adjusted model copies are used by the deployed application. The original model files are retained separately.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/mrigankadas743442-cpu/Aerial-Object-Classification.git
cd Aerial-Object-Classification
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser, normally at `http://localhost:8501`.

> The trained model files must be available in the `models/` directory. They are stored in the repository using Git LFS.

## 🌐 Live Deployment

The application is deployed using **Streamlit Community Cloud**.

**Live URL:** https://aerial-object-classification743442.streamlit.app/

**GitHub Repository:** https://github.com/mrigankadas743442-cpu/Aerial-Object-Classification

## 🔮 Future Improvements

- Validate the classifiers on larger, more diverse real-world datasets.
- Improve robustness to lighting, scale, viewpoint, and background variation.
- Add video-stream classification.
- Explore object-localization and detection methods for drawing bounding boxes around birds and drones.
- Optimize inference speed and resource consumption.
- Evaluate deployment on additional devices and platforms.

## 📝 Conclusion

This project demonstrates an end-to-end deep learning workflow for binary aerial image classification. Three architectures were trained and compared, with ResNet50 achieving the highest recorded test accuracy of **99.53%** on the 215-image test set.

The Streamlit application brings the trained models into an interactive interface with image upload, camera capture, prediction display, and model-performance comparison. The project combines deep learning, image preprocessing, evaluation, version control, and cloud deployment in one practical application.

---

<div align="center">

**Aerial Object Classification System**

Built with Python, TensorFlow, Keras, and Streamlit.

[Live Demo](https://aerial-object-classification743442.streamlit.app/) · [GitHub Repository](https://github.com/mrigankadas743442-cpu/Aerial-Object-Classification)

</div>
## 👨‍💻 Author

**Mriganka Das**

MCA Graduate | AI/ML & Data Science Enthusiast

- **GitHub:** [mrigankadas743442-cpu](https://github.com/mrigankadas743442-cpu)
