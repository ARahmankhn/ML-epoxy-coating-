"""The nine regressors compared in the paper, with nested hyperparameter tuning (Table S2)."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from common import GP

# Table S2: hyperparameter grids searched inside each training fold (5-fold inner CV, RMSE)
GRIDS = {
    "k-nearest neighbours (tuned)": {"kneighborsregressor__n_neighbors": list(range(1, 11)),
                                     "kneighborsregressor__weights": ["uniform", "distance"]},
    "SVR (tuned)": {"svr__C": [1, 10, 100, 300, 1000], "svr__gamma": [0.01, 0.1, 0.3, 1.0],
                    "svr__epsilon": [0.01, 0.1, 0.3]},
    "Gradient boosting (tuned)": {"max_depth": [2, 3], "learning_rate": [0.05, 0.1], "n_estimators": [100, 300]},
}
ORDER = ["GP (Matérn-5/2, ARD)", "RF (original settings)", "Gradient boosting (tuned)", "Extremely randomised trees",
         "Quadratic ridge", "SVR (tuned)", "k-nearest neighbours (tuned)", "SVR (original settings)", "Linear regression"]


def make(name, seed=0, jobs=1):
    inner = KFold(5, shuffle=True, random_state=seed)
    if name == "Linear regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Quadratic ridge":
        return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if name == "k-nearest neighbours (tuned)":
        return GridSearchCV(make_pipeline(StandardScaler(), KNeighborsRegressor()), GRIDS[name], cv=inner,
                            scoring="neg_root_mean_squared_error", n_jobs=jobs)
    if name == "SVR (original settings)":  # C, gamma, epsilon from the source notebook
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=300, gamma=1.0, epsilon=0.01))
    if name == "SVR (tuned)":
        return GridSearchCV(make_pipeline(StandardScaler(), SVR(kernel="rbf")), GRIDS[name], cv=inner,
                            scoring="neg_root_mean_squared_error", n_jobs=jobs)
    if name == "RF (original settings)":
        return RandomForestRegressor(n_estimators=500, max_features=2, min_samples_leaf=1, random_state=seed, n_jobs=jobs)
    if name == "Extremely randomised trees":
        return ExtraTreesRegressor(n_estimators=500, random_state=seed, n_jobs=jobs)
    if name == "Gradient boosting (tuned)":
        return GridSearchCV(GradientBoostingRegressor(random_state=seed), GRIDS[name], cv=inner,
                            scoring="neg_root_mean_squared_error", n_jobs=jobs)
    if name == "GP (Matérn-5/2, ARD)":
        return GP(restarts=5, seed=seed)
    raise KeyError(name)
