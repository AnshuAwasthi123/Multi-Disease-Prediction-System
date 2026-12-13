# AI-Based Multi-Disease Prediction System

An interactive machine learning application designed to demonstrate diabetes and heart disease risk prediction through a Streamlit-based interface.

## Overview

This project brings together deep learning, data preprocessing, and Explainable AI to provide an interactive healthcare analytics experience.

Users can enter health-related parameters and explore model-generated predictions along with feature-level explanations.

## Key Features

- **Diabetes Prediction:** ANN-based prediction workflow.
- **Heart Disease Prediction:** Deep learning-based prediction workflow.
- **Interactive Dashboard:** User-friendly interface developed with Streamlit.
- **Data Preprocessing:** Feature scaling using trained scaler models.
- **Explainable AI:** LIME-based feature contribution explanations.
- **Visualization:** Graphical presentation of prediction-related information.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend / Interface | Streamlit |
| Machine Learning | TensorFlow, Scikit-learn |
| Data Processing | NumPy, Pandas |
| Explainable AI | LIME |
| Visualization | Matplotlib |
| Model Storage | H5, SAV, PKL |

## Project Structure

```text
multi_disease_project/
│
├── app.py
├── requirements.txt
│
├── datasets/
│
└── models/
    ├── diabetes_ann.h5
    ├── diabetes_scaler.sav
    ├── heart_dl_model.h5
    └── heart_scaler.sav
```

*Additional model and dataset files may also be present in the project.*

## Installation & Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd multi_disease_project
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Learning Outcomes

- Practical implementation of deep learning workflows.
- Integration of trained models into an interactive application.
- Data preprocessing and feature scaling.
- Exploring Explainable AI with LIME.
- Building interactive applications using Streamlit.

## Important Disclaimer

This project is developed for educational and demonstration purposes only. Its predictions are not medical diagnoses and must not be used as a substitute for professional medical advice.

## Author

**Anshu Awasthi**  
B.Tech — Information Technology

GitHub: [AnshuAwasthi123](https://github.com/AnshuAwasthi123)