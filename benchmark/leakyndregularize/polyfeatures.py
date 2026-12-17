#This code here , is a script that demonstrates the effectiveness of having a regularization and scaler 
#


import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


rng = np.random.default_rng(42)
x = np.sort(rng.uniform(-3, 3, size=30)).reshape(-1, 1)
y = np.sin(x[:, 0]) + rng.normal(0, 0.25, size=30)

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.33, random_state=42)


print(f"{'Deg':<4} | {'Unregularized (Train / Val MSE)':<33} | {'Scaled + Ridge (Train / Val MSE)':<33}")
print("-" * 78)

for deg in range(13,32):
    # Case A: Raw Polynomial Regression (No scaling, no regularization)
    raw_poly = make_pipeline(
        PolynomialFeatures(degree=deg),
        LinearRegression(),
    )
    raw_poly.fit(x_train, y_train)
    raw_train_mse = mean_squared_error(y_train, raw_poly.predict(x_train))
    raw_val_mse = mean_squared_error(y_val, raw_poly.predict(x_val))

    # Case B: Scaled + Ridge Regularized Polynomial Regression
    reg_poly = make_pipeline(
        PolynomialFeatures(degree=deg),
        StandardScaler(),
        Ridge(alpha=0.01),
    )
    reg_poly.fit(x_train, y_train)
    reg_train_mse = mean_squared_error(y_train, reg_poly.predict(x_train))
    reg_val_mse = mean_squared_error(y_val, reg_poly.predict(x_val))

    print(
        f"{deg:<4} | {raw_train_mse:10.4f} / {raw_val_mse:<18.4f} | "
        f"{reg_train_mse:10.4f} / {reg_val_mse:<18.4f}"
    )
