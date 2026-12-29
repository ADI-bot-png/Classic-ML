from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np

data = pd.read_csv('diabetes.csv')

zero_as_missing_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Replace 0 with np.nan in those specific columns(These columns have missing values which are kept 0
# and hence gives a strong setback to learning of machine)
data[zero_as_missing_cols] = data[zero_as_missing_cols].replace(0, np.nan)


y = data.pop('Outcome')
x = data


x_train,x_val,y_train,y_val = train_test_split(x,y,stratify=y,random_state=46,test_size=0.2)


svm = Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('svc',SVC(C=0.49,gamma='scale'))])
svm.fit(x_train,y_train)


print(f'Train error {1-accuracy_score(y_train,svm.predict(x_train))}')
print(f'Train ROC-AUC {roc_auc_score(y_train,svm.decision_function(x_train))}')
print(f'Validation error {1-accuracy_score(y_val,svm.predict(x_val))}')
print(f'Validation ROC-AUC {roc_auc_score(y_val,svm.decision_function(x_val))}')
