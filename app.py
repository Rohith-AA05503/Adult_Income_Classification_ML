import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)
st.title("Adult Income Classification App")
st.write("Upload a test CSV file to evaluate models.")
scaler = joblib.load("models/scaler.pkl")
# Model selection
model_choice = st.selectbox(
    "Select Model",
    (
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    )
)
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    # Separate features and target
    if "income" not in df.columns:
        st.error("Uploaded CSV must contain 'income' column.")
    else:
        X = df.drop("income", axis=1)
        y = df["income"]
        # One-hot encoding
        X = pd.get_dummies(X, drop_first=True)
        # Aligning columns with training data
        trained_columns = scaler.feature_names_in_
        X = X.reindex(columns=trained_columns, fill_value=0)
        X_scaled = scaler.transform(X)
        #Model loading
        model = joblib.load(f"models/{model_choice}.pkl")
        # Predictions
        y_pred = model.predict(X_scaled)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_scaled)[:,1]
        else:
            y_prob = model.decision_function(X_scaled)
        # Metrics
        acc = accuracy_score(y, y_pred)
        prec = precision_score(y, y_pred)
        rec = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        auc = roc_auc_score(y, y_prob)
        mcc = matthews_corrcoef(y, y_pred)
        
        st.subheader("Evaluation Metrics")
        st.write(f"Accuracy: {acc:.4f}")
        st.write(f"AUC: {auc:.4f}")
        st.write(f"Precision: {prec:.4f}")
        st.write(f"Recall: {rec:.4f}")
        st.write(f"F1 Score: {f1:.4f}")
        st.write(f"MCC: {mcc:.4f}")
        
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y, y_pred)
        st.write(cm)
