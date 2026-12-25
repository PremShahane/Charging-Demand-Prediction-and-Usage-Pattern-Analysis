
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="EV Charging Dashboard",
    page_icon="⚡",
    layout="wide"
)

# -----------------------------
# LOAD DATASETS AND MODELS
# -----------------------------
@st.cache_data
def load_data():
    clean_df = pd.read_csv("/Users/premshahane/Desktop/EV_Charging/Dataset/EV_Cleaned_Data.csv")
    reg_df = pd.read_csv("/Users/premshahane/Desktop/EV_Charging/Dataset/EV_Regression_Data.csv")
    class_df = pd.read_csv("/Users/premshahane/Desktop/EV_Charging/Dataset/EV_Classification_Data.csv")
    return clean_df, reg_df, class_df

@st.cache_resource
def load_models():
    reg_model = joblib.load("/Users/premshahane/Desktop/EV_Charging/models/best_regression_model.pkl")
    clf_model = joblib.load("/Users/premshahane/Desktop/EV_Charging/models/best_classification_model.pkl")
    return reg_model, clf_model

df, reg_df, class_df = load_data()
reg_model, clf_model = load_models()

location_encoder = joblib.load("/Users/premshahane/Desktop/EV_Charging/models/location_encoder.pkl")
time_encoder = joblib.load("/Users/premshahane/Desktop/EV_Charging/models/time_encoder.pkl")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("⚡ EV Charging Analytics")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "EDA",
        "Regression Prediction",
        "Classification Prediction",
        "Model Insights"
    ]
)

# -----------------------------
# OVERVIEW
# -----------------------------
if page == "Overview":

    st.title("EV Charging Demand Dashboard")
    st.write("Electric Vehicle Charging Analysis and Prediction")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Sessions", len(df))

    if "Demand" in df.columns:
        col2.metric("Average Demand", round(df["Demand"].mean(), 2))

    if "ChargerID" in df.columns:
        col3.metric("Total Chargers", df["ChargerID"].nunique())

    if "Location" in df.columns:
        col4.metric("Total Locations", df["Location"].nunique())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    if "Demand" in df.columns:
        st.subheader("Demand Distribution")
        st.bar_chart(df["Demand"].value_counts().sort_index())

# -----------------------------
# EDA
# -----------------------------
elif page == "EDA":

    st.title("Exploratory Data Analysis")

    filtered_df = df.copy()

    # Location filter
    if "Location" in df.columns:
        locations = st.multiselect(
            "Select Location",
            df["Location"].dropna().unique(),
            default=list(df["Location"].dropna().unique())
        )
        filtered_df = filtered_df[
            filtered_df["Location"].isin(locations)
        ]

    # Charger type filter
    if "ChargerType" in df.columns:
        charger_types = st.multiselect(
            "Select Charger Type",
            df["ChargerType"].dropna().unique(),
            default=list(df["ChargerType"].dropna().unique())
        )
        filtered_df = filtered_df[
            filtered_df["ChargerType"].isin(charger_types)
        ]

    # Charger company filter
    if "ChargerCompany" in df.columns:
        companies = st.multiselect(
            "Select Charger Company",
            df["ChargerCompany"].dropna().unique(),
            default=list(df["ChargerCompany"].dropna().unique())
        )
        filtered_df = filtered_df[
            filtered_df["ChargerCompany"].isin(companies)
        ]

    st.subheader("Filtered Dataset")
    st.write("Total Records:", len(filtered_df))
    st.dataframe(filtered_df.head(100), use_container_width=True)

    if "Demand" in filtered_df.columns:
        st.subheader("Demand Distribution")
        st.bar_chart(filtered_df["Demand"].value_counts().sort_index())

    if "Hour" in filtered_df.columns and "Demand" in filtered_df.columns:
        st.subheader("Hourly Charging Demand")

        hourly = filtered_df.groupby("Hour")["Demand"].mean()
        st.line_chart(hourly)

    if "Location" in filtered_df.columns and "Demand" in filtered_df.columns:
        st.subheader("Demand by Location")

        location_demand = filtered_df.groupby("Location")["Demand"].mean()
        st.bar_chart(location_demand)

    if "ChargerType" in filtered_df.columns and "Demand" in filtered_df.columns:
        st.subheader("Demand by Charger Type")

        charger_demand = filtered_df.groupby("ChargerType")["Demand"].mean()
        st.bar_chart(charger_demand)

# -----------------------------
# REGRESSION PREDICTION
# -----------------------------
elif page == "Regression Prediction":

    st.title("EV Charging Demand Regression")

    st.write("Select an existing session to predict its numerical demand.")

    row_number = st.number_input(
        "Select Session Row",
        min_value=0,
        max_value=len(reg_df) - 1,
        value=0
    )

    target = "Demand"

    X_reg = reg_df.drop(columns=[target], errors="ignore")

    sample = X_reg.iloc[[int(row_number)]]

    st.subheader("Selected Input Features")
    st.dataframe(sample, use_container_width=True)

    if st.button("Predict Demand"):

        sample["Location"] = location_encoder.transform(sample["Location"])
        sample["TimeOfDay"] = time_encoder.transform(sample["TimeOfDay"])

        prediction = reg_model.predict(sample)

        st.success(
            f"Predicted Charging Demand: {prediction[0]:.2f}"
        )


# -----------------------------
# CLASSIFICATION PREDICTION
# -----------------------------
elif page == "Classification Prediction":

    st.title("EV Charging Demand Classification")

    st.write("Select an existing session to predict its demand category.")

    row_number = st.number_input(
        "Select Session Row",
        min_value=0,
        max_value=len(class_df) - 1,
        value=0
    )

    target = "Demand_Category"

    X_class = class_df.drop(columns=[target], errors="ignore")

    sample = X_class.iloc[[int(row_number)]].copy()

    st.subheader("Selected Input Features")
    st.dataframe(sample, use_container_width=True)

    if st.button("Predict Demand Category"):

        prediction = clf_model.predict(sample)

        st.success(f"Predicted Demand Category: {prediction[0]}")

        if hasattr(clf_model, "predict_proba"):

            probabilities = clf_model.predict_proba(sample)[0]

            st.subheader("Prediction Probabilities")

            probability_df = pd.DataFrame({
                "Category": clf_model.classes_,
                "Probability": probabilities
            })

            st.bar_chart(
                probability_df.set_index("Category")
            )

# -----------------------------
# MODEL INSIGHTS
# -----------------------------
elif page == "Model Insights":

    st.title("Model Insights")

    st.subheader("Regression Feature Importance")

    if hasattr(reg_model, "feature_importances_"):
        reg_importance = pd.DataFrame({
            "Feature": reg_df.drop(
                columns=["Demand"], errors="ignore"
            ).columns,
            "Importance": reg_model.feature_importances_
        })

        reg_importance = reg_importance.sort_values(
            "Importance", ascending=False
        )

        st.bar_chart(
            reg_importance.set_index("Feature")
        )
    else:
        st.info("Feature importance is not available for this regression model.")

    st.subheader("Classification Feature Importance")

    if hasattr(clf_model, "feature_importances_"):
        clf_importance = pd.DataFrame({
            "Feature": class_df.drop(
                columns=["Demand_Category"], errors="ignore"
            ).columns,
            "Importance": clf_model.feature_importances_
        })

        clf_importance = clf_importance.sort_values(
            "Importance", ascending=False
        )

        st.bar_chart(
            clf_importance.set_index("Feature")
        )
    else:
        st.info("Feature importance is not available for this classification model.")

st.sidebar.markdown("---")
st.sidebar.caption("EV Charging Demand Prediction Project")
