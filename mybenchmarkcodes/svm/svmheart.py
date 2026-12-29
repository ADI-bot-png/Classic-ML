import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)


y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")

x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.2, random_state=42
)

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

svm.fit(x_train, y_train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("5-Fold CV Accuracy:  ", round(cross_val_score(svm, x, y, cv=skf).mean(), 4))
print("5-Fold CV ROC-AUC:   ", round(cross_val_score(svm, x, y, cv=skf, scoring="roc_auc").mean(), 4))
print("Final Test Accuracy: ", round(accuracy_score(y_test, svm.predict(x_test)), 4))
print("Final Test ROC-AUC:  ", round(roc_auc_score(y_test, svm.decision_function(x_test)), 4))
print("Final Train Accuracy:", round(accuracy_score(y_train, svm.predict(x_train)), 4))
print("Final Train ROC-AUC: ", round(roc_auc_score(y_train, svm.decision_function(x_train)), 4))
