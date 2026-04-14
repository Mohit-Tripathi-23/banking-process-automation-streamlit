import os
import pickle
import pandas as pd
import streamlit as st

MODEL_PATH = "models/banking_automation_model.pkl"

st.set_page_config(page_title="Banking Process Automation", layout="wide")

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict_application(model, input_df: pd.DataFrame):
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    return prediction, probabilities

def decision_label(pred: int) -> str:
    mapping = {
        0: "Rejected",
        1: "Manual Review",
        2: "Auto Approved"
    }
    return mapping.get(pred, "Unknown")

def main():
    st.title("AI-Powered Banking Process Automation Dashboard")
    st.write(
        "This application simulates automation for banking workflows such as "
        "document verification, application screening, and intelligent decision support."
    )

    if not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Run train_model.py first.")
        return

    model = load_model()

    tab1, tab2, tab3 = st.tabs(["Application Scoring", "Batch Upload", "Workflow Analytics"])

    with tab1:
        st.subheader("Single Application Assessment")

        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Applicant Age", 18, 70, 30)
            monthly_income = st.number_input("Monthly Income", min_value=5000, max_value=500000, value=40000, step=1000)
            credit_score = st.slider("Credit Score", 300, 900, 700)
            loan_amount = st.number_input("Requested Loan Amount", min_value=10000, max_value=5000000, value=300000, step=10000)

        with col2:
            existing_loans = st.slider("Existing Loans Count", 0, 10, 1)
            missed_payments = st.slider("Missed Payments (Last 12 Months)", 0, 12, 0)
            documents_complete = st.selectbox("Documents Complete?", ["Yes", "No"])
            employment_verified = st.selectbox("Employment Verified?", ["Yes", "No"])

        input_data = pd.DataFrame([{
            "age": age,
            "monthly_income": monthly_income,
            "credit_score": credit_score,
            "loan_amount": loan_amount,
            "existing_loans": existing_loans,
            "missed_payments": missed_payments,
            "documents_complete": 1 if documents_complete == "Yes" else 0,
            "employment_verified": 1 if employment_verified == "Yes" else 0
        }])

        if st.button("Evaluate Application"):
            pred, probs = predict_application(model, input_data)
            label = decision_label(pred)

            st.success(f"System Recommendation: **{label}**")

            prob_df = pd.DataFrame({
                "Decision": ["Rejected", "Manual Review", "Auto Approved"],
                "Probability": probs
            })
            st.bar_chart(prob_df.set_index("Decision"))

            st.markdown("### Decision Explanation")
            reasons = []

            if credit_score < 650:
                reasons.append("- Credit score is below preferred threshold.")
            if missed_payments > 2:
                reasons.append("- High missed payment history detected.")
            if documents_complete == "No":
                reasons.append("- Application documents are incomplete.")
            if employment_verified == "No":
                reasons.append("- Employment details are not verified.")
            if monthly_income > 0 and (loan_amount / (monthly_income * 12)) > 5:
                reasons.append("- Loan amount is high relative to annual income.")

            if reasons:
                st.warning("Potential risk factors:\n" + "\n".join(reasons))
            else:
                st.info("No major risk factors detected. Application appears suitable for faster processing.")

    with tab2:
        st.subheader("Batch Upload for Workflow Automation")
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)

                required_columns = [
                    "age", "monthly_income", "credit_score", "loan_amount",
                    "existing_loans", "missed_payments",
                    "documents_complete", "employment_verified"
                ]

                missing_cols = [col for col in required_columns if col not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols}")
                else:
                    preds = model.predict(batch_df[required_columns])
                    batch_df["system_decision"] = [decision_label(p) for p in preds]

                    st.success("Batch processing complete.")
                    st.dataframe(batch_df)

                    csv = batch_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Results CSV",
                        data=csv,
                        file_name="processed_applications.csv",
                        mime="text/csv"
                    )
            except Exception as exc:
                st.error(f"Error processing file: {exc}")

    with tab3:
        st.subheader("Workflow Analytics")

        sample_data = pd.DataFrame({
            "Decision": ["Rejected", "Manual Review", "Auto Approved"],
            "Count": [22, 35, 43]
        })
        st.bar_chart(sample_data.set_index("Decision"))

        st.markdown("### Process Optimization Insights")
        st.write("- Applications with complete documents move faster through the workflow.")
        st.write("- Low credit score and unverified employment frequently trigger manual review.")
        st.write("- AI-based pre-screening can reduce unnecessary manual checks and improve consistency.")

if __name__ == "__main__":
    main()