#SVM RBF SONAR


import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


data = pd.read_csv("sonar data.csv")

y = LabelEncoder().fit_transform(data.pop(data.columns[-1]))
x = data


#This is the normal Recommended way
x_temp, x_test, y_temp, y_test = train_test_split(
    x, y, stratify=y, test_size=0.2, random_state=29
)
x_train, x_val, y_train, y_val = train_test_split(
    x_temp, y_temp, stratify=y_temp, test_size=0.2, random_state=223
)

svm = Pipeline([
    ('scale',StandardScaler()),('SVM',SVC(kernel="rbf"))
])
svm.fit(x_train, y_train)
model = svm.named_steps['SVM']

y_predt = svm.predict(x_train)
y_predv = svm.predict(x_val)

scoret = cross_val_score(svm, x_train, y_train, cv=5)
scorev = cross_val_score(svm , x_val, y_val , cv = 5)
n_params = model.dual_coef_.size + model.intercept_.size

print("Trainable parameters:", n_params)
print('--training--')
print(f"Mean CV Score:  {round(scoret.mean(), 5)}")
print(f"Final Accuracy: {round(accuracy_score(y_train, y_predt), 5)}")

print('--validation--')
print(f"Mean CV Score:  {round(scorev.mean(), 5)}")
print(f"Final Accuracy: {round(accuracy_score(y_val, y_predv), 5)}")


