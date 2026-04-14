import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "banking_automation_model.pkl")

def generate_synthetic_data(n_samples: int = 2000) -> pd.DataFrame:
    np.random.seed(42)

    age = np.random.randint(21, 61, n_samples)
    monthly_income = np.random.randint(15000, 150000, n_samples)
    credit_score = np.random.randint(300, 901, n_samples)
    loan_amount = np.random.randint(50000, 1500000, n_samples)
    existing_loans = np.random.randint(0, 6, n_samples)
    missed_payments = np.random.randint(0, 8, n_samples)
    documents_complete = np.random.choice([0, 1], n_samples, p=[0.2, 0.8])
    employment_verified = np.random.choice([0, 1], n_samples, p=[0.15, 0.85])

    data = pd.DataFrame({
        "age": age,
        "monthly_income": monthly_income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "existing_loans": existing_loans,
        "missed_payments": missed_payments,
        "documents_complete": documents_complete,
        "employment_verified": employment_verified
    })

    labels = []
    for _, row in data.iterrows():
        risk_score = 0

        if row["credit_score"] < 600:
            risk_score += 2
        elif row["credit_score"] < 700:
            risk_score += 1

        if row["missed_payments"] >= 3:
            risk_score += 2
        elif row["missed_payments"] > 0:
            risk_score += 1

        if row["documents_complete"] == 0:
            risk_score += 2

        if row["employment_verified"] == 0:
            risk_score += 1

        annual_income = row["monthly_income"] * 12
        if row["loan_amount"] > annual_income * 5:
            risk_score += 2
        elif row["loan_amount"] > annual_income * 3:
            risk_score += 1

        if risk_score >= 5:
            labels.append(0)  # Rejected
        elif risk_score >= 3:
            labels.append(1)  # Manual Review
        else:
            labels.append(2)  # Auto Approved

    data["target"] = labels
    return data

def train_and_save_model():
    df = generate_synthetic_data()

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save_model()