"""Pre-registered linear classifiers (logistic regression) used by E1-E3."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
MAX_ITER = 5000


def logistic_regression(c: float) -> LogisticRegression:
    """Multinomial logistic regression with the pre-registered settings."""
    return LogisticRegression(C=c, solver="lbfgs", max_iter=MAX_ITER, class_weight="balanced")


def standardised_logreg(c: float) -> Pipeline:
    """StandardScaler + logistic regression (texture features and CNN embeddings)."""
    return make_pipeline(StandardScaler(), logistic_regression(c))


def magnification_spline_logreg(c: float) -> Pipeline:
    """Cubic spline basis of log10(magnification) + scaler + logistic regression (E1)."""
    return make_pipeline(
        SplineTransformer(n_knots=5, degree=3), StandardScaler(), logistic_regression(c)
    )
