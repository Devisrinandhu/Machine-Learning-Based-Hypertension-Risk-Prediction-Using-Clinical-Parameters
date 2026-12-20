import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)
import matplotlib.pyplot as plt

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Stark Solutions",
    page_icon="❤️",
    layout="wide"
)

# CUSTOM THEME
st.markdown("""
<style>
.stApp {
    background-color: #080d18;
    color: #ffffff;
}
h1, h2, h3 {
    color: #00d9ff;
}
.stButton>button {
    background-color: #00a6c7;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ STARK SOLUTIONS")
st.subheader("ML-Based Hypertension Risk Prediction")
st.caption("Educational tool, not a medical diagnosis.")

# PROJECT PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "backend", "data")
MODEL_PATH = os.path.join(BASE_DIR, "backend", "models")

os.makedirs(MODEL_PATH, exist_ok=True)


# DATASET LOADING
@st.cache_data
def load_dataset():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "backend/data folder not found. "
            "Please upload your CSV dataset."
        )

    files = [
        os.path.join(DATA_PATH, file)
        for file in os.listdir(DATA_PATH)
        if file.endswith(".csv")
    ]

    if not files:
        raise FileNotFoundError(
            "No CSV dataset found in backend/data/"
        )

    datasets = [pd.read_csv(file) for file in files]

    return pd.concat(datasets, ignore_index=True)


# DATA PREPROCESSING
def preprocess_data(df):

    df.columns = df.columns.str.lower().str.strip()

    column_mapping = {
        "age": ["age"],
        "gender": ["gender", "sex"],
        "bmi": ["bmi"],
        "heart_rate": ["heart_rate", "heartrate"],
        "cholesterol": ["cholesterol", "totchol"],
        "glucose": ["glucose"],
        "smoking": ["smoking", "currentsmoker"],
        "target": ["hypertension", "prevalenthyp"]
    }

    cleaned = pd.DataFrame(index=df.index)

    for feature, aliases in column_mapping.items():

        for column in aliases:

            if column in df.columns:
                cleaned[feature] = pd.to_numeric(
                    df[column], errors="coerce"
                )
                break

    if "target" not in cleaned.columns:
        raise ValueError(
            "Hypertension target column not found."
        )

    features = [
        col for col in column_mapping
        if col != "target" and col in cleaned.columns
    ]

    if not features:
        raise ValueError("No valid input features found.")

    cleaned = cleaned.dropna(subset=["target"])
    cleaned["target"] = (cleaned["target"] > 0).astype(int)

    cleaned = cleaned.drop_duplicates()

    if cleaned["target"].nunique() != 2:
        raise ValueError("Dataset must contain both target classes.")

    return cleaned, features


# MODEL TRAINING
def train_model(df, features):

    X = df[features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    algorithms = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ),
            {"model__C": [0.1, 1, 10]}
        ),

        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42
            ),
            {"model__n_estimators": [100, 200]}
        ),

        "SVM": (
            SVC(
                probability=True,
                class_weight="balanced"
            ),
            {"model__C": [0.1, 1, 10]}
        )
    }

    results = {}
    best_model = None
    best_score = -1

    for name, (algorithm, parameters) in algorithms.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", algorithm)
        ])

        search = GridSearchCV(
            pipeline,
            parameters,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        score = search.best_score_
        results[name] = score

        if score > best_score:
            best_score = score
            best_model = search.best_estimator_

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    artifact = {
        "model": best_model,
        "features": features
    }

    joblib.dump(
        artifact,
        os.path.join(MODEL_PATH, "model.pkl")
    )

    return artifact, metrics, y_test, predictions, probabilities, results


# LOAD DATA
try:

    dataset = load_dataset()
    dataset, features = preprocess_data(dataset)

    st.success(
        f"Dataset loaded successfully: {len(dataset)} records"
    )

except Exception as error:

    st.error(f"Dataset Error: {error}")
    st.stop()


# TRAINING
if st.button("Train Machine Learning Models"):

    try:

        with st.spinner("Training models..."):

            artifact, metrics, y_test, predictions, probabilities, results = (
                train_model(dataset, features)
            )

            st.session_state["artifact"] = artifact
            st.session_state["metrics"] = metrics
            st.session_state["y_test"] = y_test
            st.session_state["predictions"] = predictions
            st.session_state["probabilities"] = probabilities
            st.session_state["results"] = results

        st.success("Model training completed!")

    except Exception as error:
        st.error(f"Training error: {error}")


# PERFORMANCE
if "metrics" in st.session_state:

    st.header("Model Performance")

    metrics = st.session_state["metrics"]

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.subheader("Model Comparison")

    st.bar_chart(st.session_state["results"])

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        st.session_state["y_test"],
        st.session_state["predictions"]
    )

    st.write(cm)

    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(
        st.session_state["y_test"],
        st.session_state["probabilities"]
    )

    fig, ax = plt.subplots()

    ax.plot(fpr, tpr, label="ROC Curve")
    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# PATIENT PREDICTION
st.header("Hypertension Risk Prediction")

if "artifact" not in st.session_state:

    st.info("Train the model first.")

else:

    artifact = st.session_state["artifact"]

    with st.form("patient_details"):

        age = st.number_input("Age", 18, 100, 35)

        gender = st.selectbox("Gender", [0, 1])

        bmi = st.number_input("BMI", 12.0, 60.0, 22.0)

        heart_rate = st.number_input(
            "Heart Rate", 40, 180, 72
        )

        cholesterol = st.number_input(
            "Cholesterol", 100, 400, 180
        )

        glucose = st.number_input(
            "Glucose", 50, 400, 90
        )

        smoking = st.selectbox("Smoking", [0, 1])

        submit = st.form_submit_button("Predict Risk")

    if submit:

        patient = {
            "age": age,
            "gender": gender,
            "bmi": bmi,
            "heart_rate": heart_rate,
            "cholesterol": cholesterol,
            "glucose": glucose,
            "smoking": smoking
        }

        input_data = pd.DataFrame([
            {
                feature: patient[feature]
                for feature in artifact["features"]
            }
        ])

        probability = (
            artifact["model"].predict_proba(input_data)[0][1]
            * 100
        )

        if probability < 30:
            risk = "Low"
        elif probability <= 60:
            risk = "Medium"
        else:
            risk = "High"

        st.metric(
            "Hypertension Probability",
            f"{probability:.2f}%"
        )

        st.subheader(f"Risk Category: {risk}")

        st.info(
            "Educational tool, not a medical diagnosis. "
            "This prediction is not a clinically validated risk assessment."
        )
