# AI-Powered Banking Process Automation Dashboard

This project is a Streamlit-based application that demonstrates how AI can automate manual banking processes such as application screening, document verification support, and workflow optimization.

## Features

- Single application scoring
- Batch CSV upload for bulk evaluation
- Workflow analytics dashboard
- AI-based decision recommendation:
  - Rejected
  - Manual Review
  - Auto Approved

## Tech Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- Random Forest Classifier

## Project Use Case

This project simulates a banking workflow where applications are assessed using AI and rule-based logic to reduce manual effort and improve consistency.

## Installation

```bash
git clone https://github.com/your-username/banking-process-automation-streamlit.git
cd banking-process-automation-streamlit
pip install -r requirements.txt
python train_model.py
streamlit run app.py