import kagglehub
import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------------------------------------------------
# Paths and constants
# -----------------------------------------------------------------------------

DATASET_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
IMAGES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "images")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
FEATURE_COLUMNS_PATH = os.path.join(MODEL_DIR, "feature_columns.pkl")

# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------

def load_data():
    path = kagglehub.dataset_download("blastchar/telco-customer-churn")
    csv_path = os.path.join(path, DATASET_PATH)
    df = pd.read_csv(csv_path)
    return df

# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = df["TotalCharges"].replace(" ", "0")
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df

# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------

def save_visualizations(viz_df: pd.DataFrame, images_dir: str):
    os.makedirs(images_dir, exist_ok=True)
    sns.set_style("whitegrid")

    # Churn distribution countplot
    plt.figure(figsize=(8, 6))
    sns.countplot(data=viz_df, x="Churn", palette="Set2")
    plt.title("Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.xticks([0, 1], ["No", "Yes"])
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "churn_distribution.png"))
    plt.close()

    # Correlation heatmap on numeric features
    numeric_columns = viz_df.select_dtypes(include=["int64", "float64"]).columns
    plt.figure(figsize=(12, 10))
    corr_matrix = viz_df[numeric_columns].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "correlation_heatmap.png"))
    plt.close()

    # Monthly Charges distribution histogram
    plt.figure(figsize=(10, 6))
    sns.histplot(viz_df["MonthlyCharges"], bins=30, kde=True, color="#2a9d8f")
    plt.title("Monthly Charges Distribution")
    plt.xlabel("Monthly Charges")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "monthly_charges_distribution.png"))
    plt.close()

    # Contract type vs Churn countplot
    plt.figure(figsize=(10, 6))
    sns.countplot(data=viz_df, x="Contract", hue="Churn", palette="Set1")
    plt.title("Contract Type vs Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Count")
    plt.legend(title="Churn", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "contract_vs_churn.png"))
    plt.close()

    print("Visualizations saved successfully")

# -----------------------------------------------------------------------------
# Model Training
# -----------------------------------------------------------------------------

def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("Model trained successfully")
    return model

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def evaluate_model(model: LogisticRegression, X_test: pd.DataFrame, y_test: pd.Series):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    return cm

# -----------------------------------------------------------------------------
# Model Saving
# -----------------------------------------------------------------------------

def save_model(model: LogisticRegression, feature_columns, model_path: str, feature_columns_path: str):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)
    with open(feature_columns_path, "wb") as columns_file:
        pickle.dump(feature_columns, columns_file)
    print("Model saved successfully")

# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def main():
    df = load_data()

    print(df.head())
    print(df.shape)
    print(df.info())
    print(df.isnull().sum())
    print((df["TotalCharges"] == " ").sum())
    print(df["TotalCharges"].unique())

    viz_df = df.copy()
    df = preprocess_data(df)

    save_visualizations(viz_df, IMAGES_DIR)

    model_df = pd.get_dummies(df, drop_first=True)
    print(model_df.head())

    X = model_df.drop("Churn", axis=1)
    y = model_df["Churn"]

    print(X.shape)
    print(y.shape)
    print(model_df.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    print(X_train.shape)
    print(X_test.shape)

    model = train_model(X_train, y_train)
    cm = evaluate_model(model, X_test, y_test)

    # Confusion matrix heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "confusion_matrix.png"))
    plt.close()

    save_model(model, X.columns.tolist(), MODEL_PATH, FEATURE_COLUMNS_PATH)

if __name__ == "__main__":
    main()
