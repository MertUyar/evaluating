import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             mean_squared_error, mean_squared_log_error,
                             median_absolute_error, precision_recall_curve,
                             r2_score, roc_auc_score, roc_curve)

# Helper fuctions and data

X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, y_train = X[:int(0.8*len(X))], y[:int(0.8*len(y))]
X_test, y_test = X[int(0.8*len(X)):], y[int(0.8*len(y)):]

# Train classifier
clf = RandomForestClassifier(n_estimators=10, max_depth=1, random_state=42)
clf.fit(X_train, y_train)
y_scores = clf.predict_proba(X_test)

# Own functions

def plot_pr_curve(y: np.ndarray, y_scores: np.ndarray):
    """Zeichnet die Kurve für die Precision und den Recall für die wahren Klassenlabels y und die vorhergesagten Labels mit ihrer Wahrscheinlichkeit"""

    precision, recall, thresholds = precision_recall_curve(
        y_true=y, probas_pred=y_scores[:, 1]
    )

    # Plot PR Curve
    plt.figure()
    plt.plot(recall, precision, 'o-', label="Thresholds")
    for idx, theta in enumerate(thresholds):
      plt.annotate(f'{theta:.2f}', (recall[idx], precision[idx]))
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.show()
    return thresholds

def plot_pr_curve_custom(y: np.ndarray, y_scores: np.ndarray, num_thresholds: int=10):
  '''Eigene Implementierung der PR-Kurve'''

  # Berechne maximalen Wert für obere Threshold Grenze
  max_score = y_scores[:, 1].max()
  thresholds = np.linspace(start=0.0, stop=max_score, num=num_thresholds)

  # Berechne Precision und Recall für alle Thresholds
  precision_list = []
  recall_list = []
  for theta in thresholds:
    pred = y_scores[:, 1] >= theta
    TP = np.logical_and(pred == 1, y==1).sum()
    FP = np.logical_and(pred == 1, y==0).sum()
    FN = np.logical_and(pred == 0, y==1).sum()
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    precision_list.append(precision)
    recall_list.append(recall)
  
  # Plotte Ergebnisse
  plt.plot(recall_list, precision_list, 'o-', label="Thresholds")
  for idx, theta in enumerate(thresholds):
    plt.annotate(f'{theta:.2f}', (recall_list[idx], precision_list[idx]))
  plt.title("Precision-Recall Curve")
  plt.xlabel("Recall")
  plt.ylabel("Precision")
  plt.legend()
  plt.tight_layout()
  plt.show()

  def plot_roc_curve(y, y_scores):
    """Zeichnet die Receiver-Operating-Characteristic-Kurve für die wahren Klassenlabels y und die vorhergesagten Labels mit ihrer Wahrscheinlichkeit"""

    # Berechne FPR und TPR
    fpr, tpr, thresholds = roc_curve(y_true=y, y_score=y_scores[:, 1])
    # Berechne Area under Curve
    auc = roc_auc_score(y, y_scores[:, 1])
    
    # Plotte ROC Curve
    plt.figure()
    plt.plot(fpr, tpr, 'o-')
    plt.plot([0, 1], [0, 1], linestyle="--", c="r")
    plt.title(f"ROC Curve ($AUC={auc:.2f}$)")
    plt.xlabel("False Positives Rate")
    plt.ylabel("True Positives Rate")
    plt.show()

def plot_confusion_matrix(y_test: np.ndarray, y_scores: np.ndarray, threshold: int):
    """Zeichnet die Konfusionsmatrix für die wahren Labels y und die vorhergesagten Labels y_pred"""
    # Get tpr and fpr values for all thresholds
    y_pred = y_scores[:, 1] >= threshold
    cm = confusion_matrix(y_test, y_pred)
    df_cm = pd.DataFrame(cm)
    sns.heatmap(df_cm, annot=True, cmap=plt.cm.Greens)
    plt.title("Confusion matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.grid(False)
    plt.show()

