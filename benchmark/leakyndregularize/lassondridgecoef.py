#This is here a code snippet which demonstrates the rigidity shown by Lasso regularization, where Lasso turns the non_informative
#coeffcicients to straight 0 but the ridge regression turns smoothens them out to zero , such that , the coefficients are not zero but exremely small 


import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


x, y = make_regression(n_samples=1600, n_features=20, n_informative=8, noise=10.0, random_state=42)


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=21)


lasso = make_pipeline(StandardScaler(), Lasso(alpha=1.0))
ridge = make_pipeline(StandardScaler(), Ridge(alpha=0.05))

lasso.fit(x_train, y_train)
ridge.fit(x_train, y_train)


lasso_coefs = lasso[-1].coef_
ridge_coefs = ridge[-1].coef_

print("Lasso non-zero features:", np.sum(lasso_coefs != 0), "/ 50")
print("Ridge non-zero features:", np.sum(ridge_coefs != 0), "/ 50")
print("\nLasso coefs:\n", np.round(lasso_coefs, 2).reshape(4,5))
print("\nRidge coefs:\n", np.round(ridge_coefs, 2).reshape(4,5))
