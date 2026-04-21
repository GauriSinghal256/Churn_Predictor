# ChurnLens — Customer Churn Analyzer

ML-powered churn analytics dashboard with real-time predictions.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open browser
# http://localhost:5050
```

## 📁 Project Structure

```
churn_analyzer/
├── app.py               # Flask backend + ML model
├── telco_churn.csv      # Sample dataset (1000 rows)
├── requirements.txt
└── static/
    └── index.html       # Frontend dashboard
```

## 🔧 Features

| Tab        | Description |
|------------|-------------|
| Dashboard  | Stats, 8 charts, model metrics |
| Predict    | Real-time churn probability with risk factors |
| Upload     | Upload your own CSV to retrain the model |
| History    | SQLite log of all predictions |

## 📊 ML Model

- **Algorithm**: Gradient Boosting Classifier (sklearn)
- **Features**: 15 customer attributes (categorical + numerical)
- **Preprocessing**: LabelEncoder + StandardScaler
- **Evaluation**: Accuracy, AUC-ROC, Confusion Matrix, Classification Report

## 📂 Using Your Own Data (Kaggle Telco Churn)

1. Download from: https://www.kaggle.com/blastchar/telco-customer-churn
2. Go to the **Upload Data** tab
3. Drop the CSV file — model retrains automatically!

Required columns: `Churn`, `tenure`, `MonthlyCharges`, `TotalCharges`

## 🗄️ Database

Predictions are auto-saved to `churn.db` (SQLite) in the working directory.
View history in the **History** tab.
