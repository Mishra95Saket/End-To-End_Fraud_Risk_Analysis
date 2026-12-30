import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def preprocess(df, target_col="fraud_reported"):
    df = df.copy()
    df[target_col] = df[target_col].map({"Y":1, "N":0})  # adapt if needed

    # Simple one-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    # Handle imbalance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    return X_train_res, X_test, y_train_res, y_test
