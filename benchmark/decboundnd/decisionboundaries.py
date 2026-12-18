import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


xc, yc = make_circles(n_samples=500, noise=0.2, factor=0.0985, random_state=42)
xm, ym = make_moons(n_samples=500, shuffle=True, noise=0.0876, random_state=37)

xc_train, xc_test, yc_train, yc_test = train_test_split(
    xc, yc, stratify=yc, test_size=0.2, random_state=41
)
xm_train, xm_test, ym_train, ym_test = train_test_split(
    xm, ym, stratify=ym, test_size=0.2, random_state=40
)


datasets = [
    ("make_circles", (xc_train, xc_test, yc_train, yc_test)),
    ("make_moons", (xm_train, xm_test, ym_train, ym_test)),
]

models = [
    ("Logistic Regression", LogisticRegression()),
    ("SVC (RBF)", SVC()),
    ("LDA", LinearDiscriminantAnalysis()),
    ("QDA", QuadraticDiscriminantAnalysis()),
]

# 3. Train, print accuracies, and plot 4 graphs side by side per dataset
for ds_name, (X_tr, X_te, y_tr, y_te) in datasets:
    print(f"-- {ds_name} --")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
    fig.suptitle(f"Decision Boundaries: {ds_name}", fontsize=14, fontweight="bold")

    for ax, (model_name, clf) in zip(axes, models):
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        print(f"{model_name:<20}: {acc:.4f}")

        DecisionBoundaryDisplay.from_estimator(
            clf,
            X_tr,
            cmap=plt.cm.coolwarm,
            alpha=0.6,
            ax=ax,
            response_method="predict",
            grid_resolution= 5000,
        )
        ax.scatter(
            X_te[:, 0],
            X_te[:, 1],
            c=y_te,
            cmap=plt.cm.coolwarm,
            edgecolors="k",
            s=30,
        )
        ax.set_title(f"{model_name}\nTest Acc: {acc:.2%}")
        ax.set_xticks(())
        ax.set_yticks(())

    plt.show()
    print()
