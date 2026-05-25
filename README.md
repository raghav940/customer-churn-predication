# Customer Churn Prediction

This project is a professional end-to-end customer churn prediction portfolio project built for deployment and GitHub demonstration.

## Project Overview

The goal of this project is to predict whether a telecom customer will churn based on account, service, and billing information. It includes data preprocessing, model training, evaluation, visualization, and an interactive Streamlit dashboard.

## Dataset

The dataset is the Telco Customer Churn dataset. It includes features such as:

- Customer demographic information
- Account and service plan details
- Billing and payment methods
- Churn label indicating whether the customer canceled service

## Preprocessing Steps

- Handle blank values in `TotalCharges`
- Convert `TotalCharges` to numeric float
- Drop `customerID` identifier column
- Map `Churn` to binary values
- One-hot encode categorical columns
- Split data into training and test sets

## Machine Learning Model

- Logistic Regression
- Implemented using `scikit-learn`
- Trained on 80% of the data and evaluated on 20%

## Evaluation Metrics

The model is evaluated using:

- Accuracy score
- Classification report
- Confusion matrix

## Visualizations

Saved visualizations are available in the `images/` folder:

- `churn_distribution.png`
- `correlation_heatmap.png`
- `monthly_charges_distribution.png`
- `contract_vs_churn.png`
- `confusion_matrix.png`

## Tech Stack

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- Streamlit

## Files and Structure

- `src/train_model.py` - model pipeline, preprocessing, visualization, training, evaluation, model saving
- `models/churn_model.pkl` - serialized Logistic Regression model
- `models/feature_columns.pkl` - saved feature mapping for dashboard input
- `app/app.py` - Streamlit dashboard for interactive churn prediction
- `images/` - saved visualization assets

## Deployment

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training pipeline:

```bash
python src/train_model.py
```

Launch the dashboard:

```bash
streamlit run app/app.py
```

## Future Improvements

- Add feature scaling and regularization tuning
- Experiment with tree-based models or ensemble methods
- Add a preprocessing pipeline with `sklearn` transformers
- Add automated model monitoring and CI/CD deployment
