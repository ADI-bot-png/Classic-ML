#This is the the code that is used to demonstrate how validation and final accuracy is altered if the model preprocessors get leaked into the whole dataset

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


data = pd.read_csv("Iris.csv")
x = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = LabelEncoder().fit_transform(data["Species"])

#Here the x is passed through standardscaler, pca before splitting
x_leaky = StandardScaler().fit_transform(x)
x_leaky = PCA(n_components=2, random_state=40).fit_transform(x_leaky)

x_train_l, x_test_l, y_train_l, y_test_l = train_test_split(
    x_leaky, y, stratify=y, test_size=0.4, random_state=29
)

svm_leaky = SVC(kernel="rbf")
svm_leaky.fit(x_train_l, y_train_l)

y_pred_l = svm_leaky.predict(x_test_l)
score_l = cross_val_score(svm_leaky, x_train_l, y_train_l, cv=5)

print("--- LEAKY (PCA Before Split) ---")
print(f"Mean CV Score:  {round(score_l.mean(), 5)}")
print(f"Final Accuracy: {round(accuracy_score(y_test_l, y_pred_l), 5)}\n")

#This is the normal Recommended way 
x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.4, random_state=29
)

svm_clean = make_pipeline(
    StandardScaler(), PCA(n_components=2, random_state=40), SVC(kernel="rbf")
)
svm_clean.fit(x_train, y_train)

y_pred = svm_clean.predict(x_test)
score = cross_val_score(svm_clean, x_train, y_train, cv=5)

print("--- CLEAN (Pipeline After Split) ---")
print(f"Mean CV Score:  {round(score.mean(), 5)}")
print(f"Final Accuracy: {round(accuracy_score(y_test, y_pred), 5)}")
