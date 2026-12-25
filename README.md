# ⚡ EV Charging Demand Prediction and Usage Pattern Analysis

An end-to-end Machine Learning project focused on analyzing Electric Vehicle (EV) charging patterns, predicting charging demand, and identifying usage trends to support smarter EV charging infrastructure planning.

## 📌 Project Overview

With the increasing adoption of Electric Vehicles, understanding charging demand and user charging behavior is essential for efficient energy management.

This project leverages historical EV charging session data to:

- Predict numerical EV charging demand using Regression.
- Classify charging sessions into High Demand and Low Demand categories.
- Analyze charging patterns based on time, location, and charger characteristics.
- Identify key factors influencing EV charging demand.
- Provide interactive visualizations and predictions through a Streamlit dashboard.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess historical charging data.
- Perform feature engineering to extract meaningful patterns.
- Develop regression and classification models.
- Handle class imbalance using SMOTE.
- Evaluate model performance using appropriate evaluation metrics.
- Interpret model predictions using Feature Importance, SHAP, and LIME.
- Build an interactive Streamlit dashboard.

## 🗂️ Project Structure

```text
Charging-Demand-Prediction-and-Usage-Pattern-Analysis/
│
├── Dataset/
│   ├── ChargingRecords.csv
│   ├── EV_Classification_Data.csv
│   ├── EV_Cleaned_Data.csv
│   └── EV_Regression_Data.csv
│
├── models/
│   ├── best_classification_model.pkl
│   ├── best_regression_model.pkl
│   ├── location_encoder.pkl
│   └── time_encoder.pkl
│
├── app.py
├── EV_Charging_Demand_Prediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset Description

The dataset contains historical EV charging session information.

Important attributes include:

| Feature | Description |
|---|---|
| UserID | Unique user identifier |
| ChargerID | Charging station identifier |
| ChargerCompany | Charging service provider |
| Location | Charging station location |
| ChargerType | Type of EV charger |
| StartDatetime | Charging session start time |
| EndDatetime | Charging session end time |
| Duration | Charging session duration |
| Demand | Charging demand |

## ⚙️ Technologies Used

**Programming:** Python

**Data Analysis:** Pandas, NumPy

**Visualization:** Matplotlib, Seaborn, Plotly

**Machine Learning:** Scikit-learn, XGBoost, LightGBM

**Class Imbalance:** SMOTE

**Model Interpretability:** SHAP, LIME, Feature Importance

**Dashboard:** Streamlit

**Model Persistence:** Joblib

## 🔄 Project Workflow

### 1. Data Preprocessing
- Data inspection and cleaning.
- Missing value and duplicate handling.
- Outlier detection and treatment.
- Datetime conversion.
- Categorical encoding.

### 2. Exploratory Data Analysis
- Charging demand distribution.
- Hourly and daily charging trends.
- Location-wise demand analysis.
- Charger type and company analysis.
- Charging duration analysis.

### 3. Feature Engineering

Extracted useful features from charging session data:

- Hour
- Day
- Month
- DayOfWeek
- Year
- IsWeekend
- TimeOfDay
- ChargerSessionCount
- ChargerPastAvgDemand

### 4. Regression – Charging Demand Prediction

**Objective:** Predict numerical EV charging demand.

Regression models are trained and evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

The best-performing regression model is saved for future predictions.

### 5. Classification – Demand Category Prediction

**Objective:** Classify charging sessions into:

- High Demand
- Low Demand

The classification workflow includes:

- Categorical feature encoding.
- SMOTE for handling class imbalance on training data.
- Training classification algorithms.
- Model evaluation using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

The best-performing classification model is saved for future predictions.

### 6. Model Interpretability

- **Feature Importance:** Identifies important prediction features.
- **SHAP:** Explains feature contributions to model predictions.
- **LIME:** Explains individual predictions.

## 📈 Streamlit Dashboard

The project includes an interactive Streamlit dashboard with five modules:

| Module | Description |
|---|---|
| Overview | Charging session statistics and dataset overview |
| EDA | Interactive charging demand visualizations |
| Regression Prediction | Predict numerical charging demand |
| Classification Prediction | Predict High Demand or Low Demand |
| Model Insights | Visualize model feature importance where supported |

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/PremShahane/Charging-Demand-Prediction-and-Usage-Pattern-Analysis.git
```

### 2. Navigate to the Project

```bash
cd Charging-Demand-Prediction-and-Usage-Pattern-Analysis
```

### 3. Create a Virtual Environment (Optional)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Dashboard

```bash
python -m streamlit run app.py
```

## 💾 Trained Models

Pre-trained model artifacts are stored in the `models/` directory:

- `best_regression_model.pkl`
- `best_classification_model.pkl`
- `location_encoder.pkl`
- `time_encoder.pkl`

These artifacts allow the dashboard to load trained models and make predictions without retraining.

## 🔮 Future Enhancements

- Real-time EV charging demand prediction.
- Integration with live charging station data.
- Geographical visualization of charging demand.
- Charging station recommendation system.
- Advanced time-series forecasting.
- Cloud deployment of the dashboard.

## 👨‍💻 Author

**Prem Shahane**

GitHub: [PremShahane](https://github.com/PremShahane)

**Repository:** [Charging-Demand-Prediction-and-Usage-Pattern-Analysis](https://github.com/PremShahane/Charging-Demand-Prediction-and-Usage-Pattern-Analysis)

---

⭐ If you find this project useful, consider giving the repository a star!