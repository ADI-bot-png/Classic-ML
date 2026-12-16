#This code snippet takes the iris dataset(from the csv file) and calculates the validation scores (startifiedkfolds) for pipelines containing Stansdardscaler 
#and will generate as stable and expected behaviour of the ml models , this shows the use of StandardScaler() , the effect of it


import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score



data = pd.read_csv("Iris.csv")
data["SepalLengthCm"] *= 100000   #Introduction to the problem
x = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = LabelEncoder().fit_transform(data["Species"])


x_train, x_test, y_train, y_test = train_test_split(x, y, stratify= y,test_size=0.3, random_state=1)


svm = make_pipeline(StandardScaler(), SVC(kernel="linear"))
svm.fit(x_train, y_train)

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors= 4))
knn.fit(x_train,y_train)


xgb= make_pipeline(StandardScaler(), XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42))
xgb.fit(x_train,y_train)

lgbm = make_pipeline(StandardScaler(),LGBMClassifier(
    n_estimators=100,
    learning_rate=0.05,
    num_leaves=7,
    random_state=42,
    verbose = -1))
lgbm.fit(x_train, y_train)


y_predsvm = svm.predict(x_test)
y_predknn = knn.predict(x_test)
y_predxgb = xgb.predict(x_test)
y_predlgbm= lgbm.predict(x_test)

scoressvm = cross_val_score(svm, x, y, cv=5)
scoresknn = cross_val_score(knn,x,y,cv=5)
scoresxgb = cross_val_score(xgb,x,y,cv = 5)
scoreslgbm = cross_val_score(lgbm,x,y,cv = 5)


models = {
    "SVM": svm,
    "k-NN": knn,
    "XGBoost": xgb,
    "LightGBM": lgbm,
}

for name, model in models.items():
    scores = cross_val_score(model, x_train, y_train, cv=5, scoring="accuracy")
    print(f"{name} | Mean Val Accuracy: {scores.mean():.4f} (±{scores.std():.4f})")

print("Final Test Accuracy (SVM):", round(accuracy_score(y_test, y_predsvm), 4))
print("Final Test Accuracy (XGB):", round(accuracy_score(y_test, y_predxgb), 4))



#This code snippet below does the same but without the use of StandardScaler and the reasults actually say a lot about the need of Stabdardscaler to distance 
# any ml model other than tree based ensemble model


import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score



data = pd.read_csv("Iris.csv")
data["SepalLengthCm"] *= 100000   #Introduction to the problem
x = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = LabelEncoder().fit_transform(data["Species"])


x_train, x_test, y_train, y_test = train_test_split(x, y, stratify= y,test_size=0.3, random_state=1)


svm = make_pipeline(SVC(kernel="linear"))
svm.fit(x_train, y_train)

knn = make_pipeline( KNeighborsClassifier(n_neighbors= 4))
knn.fit(x_train,y_train)


xgb= make_pipeline( XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42))
xgb.fit(x_train,y_train)

lgbm = make_pipeline(LGBMClassifier(
    n_estimators=100,
    learning_rate=0.05,
    num_leaves=7,
    random_state=42,
    verbose = -1))
lgbm.fit(x_train, y_train)


y_predsvm = svm.predict(x_test)
y_predknn = knn.predict(x_test)
y_predxgb = xgb.predict(x_test)
y_predlgbm= lgbm.predict(x_test)

scoressvm = cross_val_score(svm, x, y, cv=5)
scoresknn = cross_val_score(knn,x,y,cv=5)
scoresxgb = cross_val_score(xgb,x,y,cv = 5)
scoreslgbm = cross_val_score(lgbm,x,y,cv = 5)


models = {
    "SVM": svm,
    "k-NN": knn,
    "XGBoost": xgb,
    "LightGBM": lgbm,
}

for name, model in models.items():
    scores = cross_val_score(model, x_train, y_train, cv=5, scoring="accuracy")
    print(f"{name} | Mean Val Accuracy: {scores.mean():.4f} (±{scores.std():.4f})")

print("Final Test Accuracy (SVM):", round(accuracy_score(y_test, y_predsvm), 4))
print("Final Test Accuracy (XGB):", round(accuracy_score(y_test, y_predxgb), 4))

