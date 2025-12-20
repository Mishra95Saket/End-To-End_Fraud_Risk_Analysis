from xgboost import XGBClassifier
from sklearn.metrics import classification_report

def build_xgb():
    model = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
    )
    return model

def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model
