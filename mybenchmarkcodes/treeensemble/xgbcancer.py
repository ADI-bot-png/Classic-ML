import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score,train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics import confusion_matrix

data = pd.read_csv('cancer_classification.csv')
y = data.pop(data.columns[-1])
x = data

model = XGBClassifier(
    n_estimators=60,
    learning_rate=0.05,
    max_depth=2,
    subsample=0.8,
    colsample_bytree=0.5,
    random_state=42

)

cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
x_train,x_test,y_train,y_test = train_test_split(x,y,stratify=y,random_state=32,test_size=0.2)

scores = cross_val_score(model, x_test, y_test, cv=cv, scoring="accuracy")
auc_scores = cross_val_score(model, x_test, y_test, cv=cv, scoring="roc_auc")
print(f"5-Fold CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
print(f"5-Fold CV ROC-AUC:  {auc_scores.mean():.4f} ± {auc_scores.std():.4f}")
model.fit(x_train,y_train)
print('train accuracy -',accuracy_score(y_train,model.predict(x_train)))
print('train roc-auc: ',roc_auc_score(y_train,model.predict_proba(x_train)[:, 1]))
print('Test roc-auc: ',roc_auc_score(y_test,model.predict_proba(x_test)[:, 1]))

n_trees = model.get_booster().num_boosted_rounds()


trees_df = model.get_booster().trees_to_dataframe()
total_nodes = len(trees_df)
total_leaves = len(trees_df[trees_df["Feature"] == "Leaf"])

print(f"Trees: {n_trees} | Total nodes: {total_nodes} | Leaf weights: {total_leaves}")


print(confusion_matrix(y_test,model.predict(x_test)))
