# 💳 Credit Card Fraud Detector using Random Forest & Imbalanced Data Handling

A machine learning project that automatically detects **fraudulent credit card transactions** using **Random Forest** (with class-weighted imbalance handling) and a **Logistic Regression** baseline for comparison.

The project includes dataset exploration, model training, evaluation, and a Streamlit web application for real-time fraud prediction.

---

# 📌 Features

- Credit card transaction classification
- Binary classification (LEGIT / FRAUD)
- Logistic Regression baseline model
- Random Forest with class-weighted imbalance handling
- Optional SMOTE oversampling comparison
- Automatic feature scaling (Time & Amount)
- Model evaluation with multiple metrics
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Classification Report
- Streamlit web application
- CSV batch upload with downloadable predictions

---

# 📂 Project Structure

```
credit-fraud-detection/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── creditcard.csv
│
├── notebooks/
│   ├── 01_explore_data.ipynb
│   └── 02_train_model.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
│
├── models/
│   ├── fraud_model.pkl
│   └── scalers.pkl
│
└── evaluation_results/
    └── classification_report.txt
```

---

# 🗂 Dataset

**Dataset Name**

Credit Card Fraud Detection

**Source**

Kaggle (Machine Learning Group - ULB)

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains **284,807** anonymized European credit card transactions made over two days, with **492 (0.173%)** labeled as fraud.

```
Time      → seconds elapsed since the first transaction
V1 - V28  → PCA-anonymized transaction features
Amount    → transaction value
Class     → 0 = Legit, 1 = Fraud
```

---

# 🧠 Machine Learning Models

## Model 1

Logistic Regression (Baseline)

Configuration:

- `class_weight='balanced'`
- LBFGS Solver
- Max Iterations: 1000

---

## Model 2

Random Forest (Final Model)

Configuration:

- `class_weight='balanced'`
- 200 Estimators
- Max Depth: 12
- Imbalance handled internally via balanced class weights
- SMOTE oversampling included as an optional comparison

---

# ⚙️ Technologies Used

- Python
- Scikit-Learn
- Imbalanced-Learn (SMOTE)
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/credit-fraud-detection.git
```

Move into the project

```bash
cd credit-fraud-detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## 1. Explore Dataset

Run

```
notebooks/01_explore_data.ipynb
```

This notebook performs

- Dataset inspection
- Class imbalance visualization
- Feature correlation analysis
- Hypothesis testing

---

## 2. Train Models

Run

```
notebooks/02_train_model.ipynb
```

This notebook

- Loads and scales the dataset
- Trains Logistic Regression
- Trains Random Forest
- Compares both models
- Evaluates the best model
- Saves the trained model

Saved model:

```
models/fraud_model.pkl
```

---

## 3. Evaluate Model

Evaluation metrics include

- Precision
- Recall
- F1 Score
- ROC-AUC
- AUC-PR (Average Precision)
- Confusion Matrix
- Classification Report

Outputs are stored in

```
evaluation_results/
```

---

## 4. Launch the Web Application

Run

```bash
streamlit run app.py
```

The application opens automatically in the browser.

Upload a CSV of transactions and the model predicts:

- LEGIT
- FRAUD

along with a fraud probability score for each transaction.

---

# 📊 Evaluation Metrics

The project evaluates the trained model using:

- Precision
- Recall
- F1 Score
- ROC-AUC
- AUC-PR (Average Precision)
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Classification Report

**Final Test Set Results (Random Forest):**

| Metric | Legit | Fraud |
|---|---|---|
| Precision | 1.00 | 0.83 |
| Recall | 1.00 | 0.82 |
| F1-Score | 1.00 | 0.82 |

Overall ROC-AUC: **0.981**
Overall AUC-PR: **0.826**

---

# 🖼 Sample Workflow

```
Transaction Data
        │
        ▼
Feature Scaling (Time & Amount)
        │
        ▼
Class Imbalance Handling
        │
        ▼
Logistic Regression / Random Forest
        │
        ▼
Prediction
        │
        ▼
LEGIT / FRAUD
```

---

# 📈 Future Improvements

- Transaction velocity & time-of-day feature engineering
- Gradient Boosting comparison (XGBoost / LightGBM)
- SHAP-based explainability
- Adjustable decision threshold for review teams
- Model deployment on cloud
- REST API support
- Docker deployment

---

# ⚠️ Disclaimer

This project is intended for:

- Educational purposes
- Research
- Learning Machine Learning

It is **not** a certified fraud-prevention system and should not replace professional financial risk assessment.

---

# 👨‍💻 Author

**Srujay Kokkula**