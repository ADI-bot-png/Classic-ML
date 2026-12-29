import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score

data = pd.read_csv('sonar data.csv', header=None)
y = LabelEncoder().fit_transform(data.pop(data.columns[-1]))
x = data

model = XGBClassifier(
    n_estimators=60,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.5,
    random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
auc_scores = cross_val_score(model, x, y, cv=cv, scoring="roc_auc")
print(f"5-Fold CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
print(f"5-Fold CV ROC-AUC:  {auc_scores.mean():.4f} ± {auc_scores.std():.4f}")
model.fit(x,y)
print(accuracy_score(y,model.predict(x)))
print(roc_auc_score(y,model.predict_proba(x)[:, 1]))

n_trees = model.get_booster().num_boosted_rounds()

trees_df = model.get_booster().trees_to_dataframe()
total_nodes = len(trees_df)
total_leaves = len(trees_df[trees_df["Feature"] == "Leaf"])

print(f"Trees: {n_trees} | Total nodes: {total_nodes} | Leaf weights: {total_leaves}")
