import os
import pickle
import pandas as pd
import streamlit as st

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
FEATURE_COLUMNS_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")
IMAGE_DIR = os.path.join(BASE_DIR, "images")


def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def load_feature_columns():
    with open(FEATURE_COLUMNS_PATH, "rb") as columns_file:
        return pickle.load(columns_file)


def load_dashboard_data():
    try:
        import kagglehub

        path = kagglehub.dataset_download("blastchar/telco-customer-churn")
        csv_path = os.path.join(path, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
        df = pd.read_csv(csv_path)
        df["TotalCharges"] = df["TotalCharges"].replace(" ", "0").astype(float)
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        return df
    except Exception:
        return None


def build_input_vector(inputs, feature_columns):
    row = {col: 0 for col in feature_columns}
    row["SeniorCitizen"] = int(inputs["SeniorCitizen"])
    row["tenure"] = int(inputs["tenure"])
    row["MonthlyCharges"] = float(inputs["MonthlyCharges"])
    row["TotalCharges"] = float(inputs["TotalCharges"])

    for key in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        column_name = f"{key}_{inputs[key]}"
        if column_name in row:
            row[column_name] = 1

    for category in [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]:
        column_name = f"{category}_{inputs[category]}"
        if column_name in row:
            row[column_name] = 1

    return pd.DataFrame([row])


def load_image(image_name, caption=None):
    image_path = os.path.join(IMAGE_DIR, image_name)
    if os.path.exists(image_path):
        st.image(image_path, caption=caption, use_container_width=True)
    else:
        st.warning(f"Image not found: {image_name}")


def render_header():
    st.markdown(
        "# Customer Churn Analytics Dashboard"
    )
    st.markdown(
        "<div style='color:#6c757d; font-size:16px;'>Deliver actionable retention insights with a clean business analytics experience built on customer churn prediction.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='margin-top:12px; display:flex; gap:10px; flex-wrap:wrap;'>"
        "<span style='background:#0d6efd; color:white; padding:6px 12px; border-radius:12px;'>Python</span>"
        "<span style='background:#198754; color:white; padding:6px 12px; border-radius:12px;'>scikit-learn</span>"
        "<span style='background:#fd7e14; color:white; padding:6px 12px; border-radius:12px;'>Streamlit</span>"
        "<span style='background:#6f42c1; color:white; padding:6px 12px; border-radius:12px;'>Seaborn</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_kpis(df):
    if df is None:
        return

    total_customers = len(df)
    churn_rate = df["Churn"].mean()
    retained = total_customers - int(df["Churn"].sum())
    model_accuracy = "N/A"

    st.markdown("### Key Performance Metrics")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Model Accuracy", "Pending Training")
    kpi2.metric("Total Customers", f"{total_customers:,}")
    kpi3.metric("Churn Rate", f"{churn_rate:.1%}")
    kpi4.metric("Customers Retained", f"{retained:,}")


def render_sidebar_inputs():
    st.sidebar.header("Customer Profile")
    st.sidebar.markdown("Use concise inputs to generate a business-ready churn forecast.")

    profile = {
        "gender": st.sidebar.selectbox("Gender", ["Female", "Male"]),
        "SeniorCitizen": st.sidebar.radio("Senior Citizen", [0, 1], index=0),
        "Partner": st.sidebar.selectbox("Partner", ["No", "Yes"]),
        "Dependents": st.sidebar.selectbox("Dependents", ["No", "Yes"]),
        "tenure": st.sidebar.slider("Tenure (Months)", 0, 72, 14),
    }

    st.sidebar.markdown("---")
    st.sidebar.subheader("Service Details")
    profile.update(
        {
            "PhoneService": st.sidebar.selectbox("Phone Service", ["No", "Yes"]),
            "MultipleLines": st.sidebar.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"],
            ),
            "InternetService": st.sidebar.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]),
            "OnlineSecurity": st.sidebar.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]),
            "OnlineBackup": st.sidebar.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]),
            "DeviceProtection": st.sidebar.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]),
            "TechSupport": st.sidebar.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]),
        }
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Contract & Billing")
    profile.update(
        {
            "StreamingTV": st.sidebar.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]),
            "StreamingMovies": st.sidebar.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]),
            "Contract": st.sidebar.selectbox(
                "Contract Type", ["Month-to-month", "One year", "Two year"]),
            "PaperlessBilling": st.sidebar.selectbox("Paperless Billing", ["No", "Yes"]),
            "PaymentMethod": st.sidebar.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            ),
            "MonthlyCharges": st.sidebar.number_input(
                "Monthly Charges", min_value=0.0, value=70.0, step=1.0
            ),
            "TotalCharges": st.sidebar.number_input(
                "Total Charges", min_value=0.0, value=1500.0, step=10.0
            ),
        }
    )

    return profile


def render_prediction_section(prediction, probability):
    churn_label = "Yes" if prediction == 1 else "No"
    probability_pct = f"{probability:.1%}"

    if prediction == 1:
        st.warning("**Prediction:** Customer is likely to churn.")
        st.markdown(f"### Churn Probability: **{probability_pct}**")
        st.info(
            "High-risk customers should be prioritized for retention campaigns and personalized offers."
        )
    else:
        st.success("**Prediction:** Customer is likely to stay.")
        st.markdown(f"### Churn Probability: **{probability_pct}**")
        st.info(
            "The customer currently shows strong retention signals. Monitor service usage and offer loyalty incentives."
        )


def render_business_insights():
    st.markdown("---")
    st.subheader("Business Insights")
    insights = [
        "-  Month-to-month contract customers have the highest churn risk, so retention incentives matter.",
        "-  Higher monthly charges are correlated with increased churn, indicating pricing sensitivity.",
        "-  Long-term contracts reduce churn and stabilize customer lifetime value.",
    ]
    for insight in insights:
        st.markdown(f"- {insight}")


def render_footer():
    st.markdown("---")
    st.markdown(
        "<div style='display:flex; justify-content:space-between; color:#6c757d;'>"
        "<span>Created by Rohit Shah</span>"
        "<span>Machine Learning Project</span>"
        "<span>GitHub-ready portfolio project</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Customer Churn Analytics", page_icon=":bar_chart:", layout="wide")
    render_header()

    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_COLUMNS_PATH):
        st.error(
            "Model artifacts are missing. Run `python src/train_model.py` first to generate the trained model and feature files."
        )
        return

    dashboard_df = load_dashboard_data()
    render_kpis(dashboard_df)

    profile = render_sidebar_inputs()

    model = load_model()
    feature_columns = load_feature_columns()

    prediction = None
    probability = None

    if st.sidebar.button("Run Churn Prediction", type="primary"):
        input_df = build_input_vector(profile, feature_columns)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

    left_col, right_col = st.columns([1.4, 0.9], gap="large")

    with left_col:
        st.subheader("Prediction Overview")
        if prediction is not None:
            render_prediction_section(prediction, probability)
        else:
            st.info("Complete the input form and run prediction to see results.")

        st.markdown("---")
        st.subheader("Model Visualizations")
        chart_col1, chart_col2 = st.columns(2, gap="large")
        with chart_col1:
            load_image("churn_distribution.png", caption="Churn Distribution")
            load_image("monthly_charges_distribution.png", caption="Monthly Charges")
        with chart_col2:
            load_image("contract_vs_churn.png", caption="Contract vs Churn")
            load_image("confusion_matrix.png", caption="Confusion Matrix")

    with right_col:
        st.subheader("Model Summary")
        st.markdown(
            "This dashboard is powered by a Logistic Regression retention model. Use it to evaluate churn risk and surface targeted business actions."
        )
        if dashboard_df is not None:
            st.metric("Dataset Customers", f"{len(dashboard_df):,}")
            st.metric("Churn Ratio", f"{dashboard_df['Churn'].mean():.1%}")
        else:
            st.warning("Dataset summary unavailable. Dashboard metrics are limited.")

    render_business_insights()
    render_footer()


if __name__ == "__main__":
    main()

