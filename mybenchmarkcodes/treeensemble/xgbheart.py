import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

y = (df["num"] > 0).astype(int)
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")




x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.2, random_state=42
)


num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"),
)

preprocessor = make_column_transformer(
    (num_pipe, make_column_selector(dtype_include="number")),
    (cat_pipe, make_column_selector(dtype_exclude="number")),
)


model = Pipeline([
    ("prep", preprocessor),
    ('model',XGBClassifier(

    n_estimators=70,
    max_depth=2,
    learning_rate=0.04,
    subsample=0.6,  
    colsample_bytree=0.8,  
    min_child_weight=5,  
    reg_lambda=3.0,  
    random_state=42
))
,
])

model.fit(x_train, y_train)
print()


xgb_step = model.named_steps["model"]

n_trees = xgb_step.get_booster().num_boosted_rounds()
trees_df = xgb_step.get_booster().trees_to_dataframe()
total_nodes = len(trees_df)
total_leaves = len(trees_df[trees_df["Feature"] == "Leaf"])

print(f"Trees: {n_trees} | Total nodes: {total_nodes} | Leaf weights: {total_leaves}")

print("5-Fold CV Accuracy:", round(cross_val_score(model, x_train, y_train, cv=3).mean(), 4))
print("5-Fold CV ROC-AUC:", round(cross_val_score(model, x_train, y_train, cv=3, scoring="roc_auc").mean(), 4))
print("Final Test Accuracy:", round(accuracy_score(y_test, model.predict(x_test)), 4))
print("Final Test ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]), 4))
print("Final Train Accuracy:", round(accuracy_score(y_train, model.predict(x_train)), 4))
print("Final Train ROC-AUC:", round(roc_auc_score(y_train, model.predict_proba(x_train)[:, 1]), 4))
