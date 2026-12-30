import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")

num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)

preprocessor = make_column_transformer(
    (num_pipe, make_column_selector(dtype_include="number")),
    (cat_pipe, make_column_selector(dtype_exclude="number")),
)

svm = Pipeline([
    ("prep", preprocessor),
    ("SVM", SVC(kernel="rbf")),
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_res = cross_validate(
    svm, x, y, cv=skf,
    scoring=["accuracy", "roc_auc"],
    return_train_score=True,
    return_estimator=True,
)

mean_tr_err = 1.0 - cv_res["train_accuracy"].mean()
mean_va_err = 1.0 - cv_res["test_accuracy"].mean()
mean_va_auc = cv_res["test_roc_auc"].mean()
avg_params  = int(np.mean([
    est.named_steps["SVM"].dual_coef_.size + est.named_steps["SVM"].intercept_.size
    for est in cv_res["estimator"]
]))

print(f"5-Fold Train / Val Error:  {mean_tr_err:.4f} / {mean_va_err:.4f}")
print(f"5-Fold Validation ROC-AUC: {mean_va_auc:.4f}")
print(f"Average Trainable Params:  {avg_params}")
