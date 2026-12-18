#This is the code snippet that is used for the given task , it shows how meaningless noise disrupts and degrades the working of distance based models like knn


from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings("ignore")



x,y = make_classification(
    n_samples= 1200,
    n_informative= 5,
    n_features= 5,
    shuffle=True,
    n_redundant=0,
    n_repeated=0,

)

knn = Pipeline([('scaler',StandardScaler()),('Classifier',KNeighborsClassifier(n_neighbors=4))])
lr = Pipeline([('scaler',StandardScaler()),('logistic',LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42))])
rfc = Pipeline([('scaler',StandardScaler()),('classifier',RandomForestClassifier())])


x_train, x_test,y_train,y_test = train_test_split(x,y,stratify=y,random_state=41,test_size=0.4)

knn.fit(x_train,y_train)
rfc.fit(x_train,y_train)
lr.fit(x_train,y_train)

print('-----  Without noise -----')
print(f'Random forest classifier Accuracy {round(accuracy_score(y_test,rfc.predict(x_test)),4)}')
print(f'Logistic regression Accuracy {round(accuracy_score(y_test,lr.predict(x_test)),4)}')
print(f'KNN Accuracy {round(accuracy_score(y_test,knn.predict(x_test)),4)}')







x,y = make_classification(
    n_samples= 1200,
    n_informative= 5,
    n_features= 55,
    n_redundant=0,
    n_repeated=0,
    shuffle=True,

)

knn = Pipeline([('scaler',StandardScaler()),('Classifier',KNeighborsClassifier(n_neighbors=4))])
lr = Pipeline([('scaler',StandardScaler()),('logistic',LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42))])
rfc = Pipeline([('scaler',StandardScaler()),('classifier',RandomForestClassifier())])


x_train, x_test,y_train,y_test = train_test_split(x,y,stratify=y,random_state=41,test_size=0.4)

knn.fit(x_train,y_train)
rfc.fit(x_train,y_train)
lr.fit(x_train,y_train)
print()
print()
print('-----  With noise -----')
print(f'Random forest classifier Accuracy {round(accuracy_score(y_test,rfc.predict(x_test)),4)}')
print(f'Logistic regression Accuracy {round(accuracy_score(y_test,lr.predict(x_test)),4)}')
print(f'KNN Accuracy {round(accuracy_score(y_test,knn.predict(x_test)),4)}')
