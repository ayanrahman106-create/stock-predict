"""
model.py
--------
Defines and trains the two ML models used in the project:

  1. LinearRegressionModel  — baseline model (scikit-learn LinearRegression)
  2. RandomForestModel      — ensemble model (scikit-learn RandomForestRegressor)

Both models are trained ONLY on training data to prevent data leakage.
"""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble    import RandomForestRegressor
import numpy as np


class LinearRegressionModel:
    """
    Baseline linear regression model.

    Linear Regression finds the best-fit hyperplane that minimises the
    sum of squared residuals between actual and predicted values.

    It is used here as the baseline because it is simple, interpretable,
    and fast to train.
    """

    def __init__(self):
        self.model   = LinearRegression()
        self.trained = False

    def train(self, X_train, y_train):
        """Fit the model on training data."""
        self.model.fit(X_train, y_train)
        self.trained = True

    def predict(self, X):
        """Return predictions for a feature matrix X."""
        if not self.trained:
            raise RuntimeError("Model has not been trained yet.")
        return self.model.predict(X)

    def predict_single(self, features: list):
        """Return a single prediction from a list of feature values."""
        X = np.array(features).reshape(1, -1)
        return float(self.model.predict(X)[0])

    @property
    def coefficients(self):
        """Return model coefficients (useful for interpretation)."""
        return self.model.coef_.tolist() if self.trained else []

    @property
    def intercept(self):
        return float(self.model.intercept_) if self.trained else 0.0


class RandomForestModel:
    """
    Random Forest Regression model.

    Random Forest is an ensemble of decision trees trained on random
    subsets of the training data. It can capture non-linear relationships
    and is generally more accurate than simple linear regression on
    complex financial data.

    Parameters:
        n_estimators : number of trees in the forest (default 100)
        random_state : seed for reproducibility (default 42)
    """

    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model        = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,      # use all available CPU cores
        )
        self.trained      = False

    def train(self, X_train, y_train):
        """Fit the Random Forest on training data."""
        self.model.fit(X_train, y_train)
        self.trained = True

    def predict(self, X):
        """Return predictions for a feature matrix X."""
        if not self.trained:
            raise RuntimeError("Model has not been trained yet.")
        return self.model.predict(X)

    def predict_single(self, features: list):
        """Return a single prediction from a list of feature values."""
        X = np.array(features).reshape(1, -1)
        return float(self.model.predict(X)[0])

    @property
    def feature_importances(self):
        """Return feature importance scores (useful for interpretation)."""
        return self.model.feature_importances_.tolist() if self.trained else []
