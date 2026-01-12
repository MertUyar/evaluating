import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             mean_squared_error, mean_squared_log_error,
                             median_absolute_error, precision_recall_curve,
                             r2_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB



def evaluate_metric(X: np.ndarray, y: np.ndarray, clf: sklearn.base.BaseEstimator, metric:  staticmethod.__func__) -> float:
  """Führt eine 5-fold cross validation durch und evaluiert mithilfe der übergebenen Metrik."""
  # Predict every datapoint with cross validation
  y_pred = cross_val_predict(clf, X, y, cv=5, n_jobs=-1)
  # Evaluate metric
  err = metric(y_true=y, y_pred=y_pred)
  return err

def root_mean_squared_errror(y_true, y_pred):
  rmse = np.sqrt(mean_squared_error(y_true, y_pred))
  return rmse

def test():
  X, y = datasets.fetch_california_housing(return_X_y=True)
  model = RandomForestRegressor(n_estimators=10)
  for metric, name in [
    (mean_absolute_error, "Mean Absolute Error"),
    (mean_squared_error, "Mean Squared Error"),
    (root_mean_squared_errror, "Root Mean Squared Error"),
    (mean_squared_log_error, "Mean Log Squared Error"),
    (median_absolute_error, "Median Absolute Error"),
    (r2_score, "R2 Score")]:

    # evaluate with metric
    err = evaluate_metric(X, y, model, metric)

    print(f"{name}: {err}")