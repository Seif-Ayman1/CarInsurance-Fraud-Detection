# 🚗 Vehicle Insurance Claim Fraud Detection

## 📌 Project Overview

An end-to-end Machine Learning classification system that predicts whether an insurance claim is **fraudulent** or **legitimate**. The project covers the complete ML lifecycle: data exploration, preprocessing, feature engineering, modeling, evaluation, deployment (FastAPI), and user interface (Streamlit).

---

## 📊 Dataset

- **Source**: Kaggle - Vehicle Insurance Claim Fraud Detection
- **Records**: 30,000
- **Features**: 24 (mix of categorical and numerical)
- **Target Variable**: `fraud_reported` (Y = Fraud, N = Not Fraud)
- **Class Distribution**: ~11.5% Fraud / ~88.5% Not Fraud (imbalanced)

---

## 🧭 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Dataset structure and feature types analysis
- Missing values detection (`authorities_contacted` NaN = valid 'None' category)
- Class imbalance visualization (pie chart + count plot)
- **Feature Signal Analysis**: Calculated fraud rate per category to identify which features actually have predictive power
- Categorical and numerical feature distributions vs fraud
- Correlation heatmap

### 2. Data Preprocessing
- Dropped irrelevant columns: `policy_id` (unique ID), `incident_city` (17,000+ unique values)
- Fixed `authorities_contacted`: Pandas reads 'None' as NaN → replaced with 'Nobody'
- Encoded target variable: Y → 1, N → 0
- Label Encoding for all categorical features

### 3. Feature Engineering
Created 9 new features:
| Feature | Description |
|---------|-------------|
| `incident_month` | Month extracted from date |
| `incident_day_of_week` | Day of week (0=Mon, 6=Sun) |
| `claim_diff` | total_claim - claim_amount |
| `claim_ratio` | claim_amount / total_claim |
| `no_authority` | Binary: no authority contacted (strongest fraud indicator) |
| `is_total_loss` | Binary: incident was total loss |
| `low_witnesses` | Binary: witnesses <= 1 |
| `is_night` | Binary: incident between 10PM-5AM |
| `premium_deductible_ratio` | premium / deductible |

### 4. Class Imbalance Handling
- **Random Oversampling**: Duplicated minority class (Fraud) samples to match majority
- **class_weight='balanced'**: Models penalize minority class misclassification more heavily
- Applied oversampling on **training data only** (never on test data)

### 5. Model Training
Trained and compared 7 classification algorithms:
| Model | Description |
|-------|-------------|
| Logistic Regression | Linear model with balanced class weights |
| Naive Bayes | Probabilistic classifier |
| K-Nearest Neighbors | Instance-based learning (k=7) |
| Support Vector Machine | RBF kernel with balanced weights |
| Decision Tree | Tree-based with max_depth=5 |
| Random Forest | Ensemble of 300 trees, max_depth=8 |
| Gradient Boosting | Boosted trees, 300 estimators |

### 6. Threshold Optimization
- Default threshold (0.5) is not optimal for imbalanced data
- Found optimal threshold per model using Precision-Recall curve
- Significantly improved F1-Score for fraud detection

### 7. Model Evaluation
- **Classification Reports** (Precision, Recall, F1-Score per class)
- **Confusion Matrices** (with optimal thresholds)
- **ROC-AUC Curves** for all models
- **Overfitting Analysis**: Train vs Test F1 comparison
- **Cross-Validation** (5-fold Stratified)
- **Comparison Table** with all metrics

### 8. Model Saving
Best model saved using Pickle:
- `best_model.pkl` - Trained model
- `scaler.pkl` - StandardScaler
- `label_encoders.pkl` - LabelEncoders for categorical features
- `feature_names.pkl` - Feature column names
- `optimal_threshold.pkl` - Best classification threshold

---

## 🖥 FastAPI Backend

REST API that accepts claim data and returns fraud prediction.

### Run:
```bash
cd fastapi_app
C:\Users\DELL\anaconda3\python.exe -m uvicorn main:app --reload
```

### Endpoints:
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| POST | `/predict` | Predict fraud from claim data |
| GET | `/model-info` | Model details |
| GET | `/docs` | Interactive Swagger documentation |

---

## 🌐 Streamlit Frontend

User-friendly interface for fraud prediction.

### Run:
```bash
cd streamlit_app
C:\Users\DELL\anaconda3\python.exe -m streamlit run app.py --server.headless true
```

### Features:
- Organized input form with dropdowns and sliders
- Sends requests to FastAPI backend
- Displays prediction with color coding (green = safe, red = fraud)
- Shows fraud probability and confidence

---

## 📁 Project Structure

```
CarInsurance/
├── proj.ipynb                      # Main notebook (EDA + Training)
├── car_insurance_fraud_dataset.csv # Raw dataset
├── processed_data.csv              # Processed dataset
├── best_model.pkl                  # Saved model
├── scaler.pkl                      # Saved scaler
├── label_encoders.pkl              # Saved encoders
├── feature_names.pkl               # Feature names
├── optimal_threshold.pkl           # Optimal threshold
├── fastapi_app/
│   └── main.py                     # FastAPI backend
├── streamlit_app/
│   └── app.py                      # Streamlit frontend
└── README.md                       # This file
```

---

## 🔧 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
fastapi
uvicorn
streamlit
requests
pickle (built-in)
```

---

## 📈 Key Findings

1. **Most features have weak correlation with fraud** - the dataset is synthetic with limited signal
2. **Strongest predictor**: `authorities_contacted = Nobody` → 21.1% fraud rate (2x average)
3. **Threshold optimization** was the biggest improvement for imbalanced classification
4. **Oversampling + class_weight** together handle class imbalance effectively

---

## 👤 Author

Vehicle Insurance Claim Fraud Detection - Machine Learning Project
