# Insurance fraud risk | Prioritizing claims for review

**Which claims should an analyst examine first when review capacity is limited?** This project trains an XGBoost classifier on labeled insurance claims. It explores how to flag suspicious cases while keeping the volume of false alarms manageable.

[Dataset on Mendeley Data](https://data.mendeley.com/datasets/992mh7dk9y/2) · [Preprocessing](source/preprocessing.py) · [Classifier](source/model.py) · [Evaluation](source/evaluate.py)

## Reading the evaluation

| Metric | Operational question |
| --- | --- |
| Precision | Of the claims flagged, what fraction carry a fraud label? |
| Recall | What fraction of all labeled fraud cases did the classifier find? |
| ROC AUC | How well do probability scores rank labeled fraud above other claims across thresholds? |

The evaluation script prints a classification report and ROC AUC for a stratified 20% holdout. The repository does not include a saved performance report. A flag calls for investigation and cannot establish fraud.

## Reproduce the workflow

```bash
git clone https://github.com/Mishra95Saket/End-To-End_Fraud_Risk_Analysis.git
cd End-To-End_Fraud_Risk_Analysis
conda env create -f setup.yaml
conda activate insurance_fraud_analysis
```

Create a `data` folder and save the input CSV as `data/insurance_claims.csv`. The code expects a `fraud_reported` column containing `Y` or `N`. Check for missing values, identifiers and fields created after an investigation before training.

Run this example in Python from the repository root.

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

## What to validate next

The code one-hot encodes categories before the split and applies SMOTE to the training partition only. For a stronger evaluation, fit the encoder on training data alone, compare against a baseline and test on a later time period. Report precision among the top number of claims reviewers can handle each day.

---

[Saket Mishra](https://github.com/Mishra95Saket) · [Project portfolio](https://sites.google.com/view/analystinsightimpact/project-page) · [LinkedIn](https://www.linkedin.com/in/saket-m/)
