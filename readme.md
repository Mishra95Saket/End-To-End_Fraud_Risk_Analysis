### @author-Saket Mishra

# Insurance Fraud Risk Analysis

## 🚀 Project Overview

This repository contains an end-to-end risk analytics project designed for *Fraud Detection* in insurance claims.  
Using the **Insurance Claims dataset** (with fraud labels), this project performs:

✔️ Cleaning and preprocessing  
✔️ Feature engineering and imbalance handling  
✔️ Machine learning model training  
✔️ Evaluation and business insights  

👉 **Dataset Source:** insurance_claims dataset from Mendeley Data  
🔗 Link: https://data.mendeley.com/datasets/992mh7dk9y/2

---

## 🎯 Business Questions

1. **What factors are most predictive of fraudulent insurance claims?**  
   — Understand high-level drivers such as claim amounts, incident type, customer tenure, etc.

2. **Can a machine learning model reliably distinguish between fraudulent vs. legitimate claims?**  
   — Aim for balanced precision/recall for fraud detection.

3. **What is the fraud risk profile across segments (e.g., age groups, claim types)?**  
   — Quantify where fraud risk is highest — actionable for claims teams.

4. **How can the model aid operational fraud prioritization?**  
   — Build a risk score that ranks claims by likelihood of fraud.

---

## 🧠 What the Code Does

1. Turns the text columns into numeric ones
2. Holds back 20% of claims for testing
3. Balances the training claims with SMOTE, since fraud is the smaller group
4. Trains an XGBoost classifier
5. Reports precision, recall and ROC-AUC on the held-back claims

---

## 🧾 Quick Setup

### Clone Repo
```bash
git clone https://github.com/Mishra95Saket/End-To-End_Fraud_Risk_Analysis.git
cd End-To-End_Fraud_Risk_Analysis
```

### Dependencies
```bash
conda env create -f setup.yaml
conda activate insurance_fraud_analysis
```

### Run It
Save the dataset as `data/insurance_claims.csv`, then run this from the repo folder:

```python
from source.data_loader import load_data
from source.preprocessing import preprocess
from source.model import build_xgb, train_model
from source.evaluate import evaluate

df = load_data("data/insurance_claims.csv")
X_train, X_test, y_train, y_test = preprocess(df)
model = train_model(build_xgb(), X_train, y_train)
evaluate(model, X_test, y_test)
```
