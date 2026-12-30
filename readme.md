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

## 🧠 Analytics Summary

✔ **EDA** reveals distributions, class imbalance, and correlations between features and fraud.  
✔ **Balanced modeling** using SMOTE + tree-based learners outperforms baseline logistic regression.  
✔ **SHAP feature importance** identifies top drivers of fraud risk for explainability.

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


