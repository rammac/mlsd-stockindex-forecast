"""
Classification metrics for the Buy / Hold / Sell labels (T6 section 4.1).

Plain NumPy so they can be checked by hand. Classes: 0 = Sell, 1 = Hold, 2 = Buy.

  macro-F1           headline model-quality metric: the mean of the per-class
                     F1 scores, so each class counts equally and a model cannot
                     score well by always saying Buy in a bull year
  balanced accuracy  mean of the per-class recalls
  log loss           cross-entropy of predicted probabilities (calibration)
"""

import numpy as np

CLASS_COUNT = 3


def confusion_matrix(y_true, y_pred, class_count=CLASS_COUNT):
    """matrix[i, j] = number of days with true class i predicted as class j."""
    matrix = np.zeros((class_count, class_count), dtype="int64")
    for true_class, predicted_class in zip(y_true, y_pred):
        matrix[true_class, predicted_class] += 1
    return matrix


def per_class_recall(y_true, y_pred, class_count=CLASS_COUNT):
    matrix = confusion_matrix(y_true, y_pred, class_count)
    true_counts = matrix.sum(axis=1)
    recalls = np.zeros(class_count)
    for c in range(class_count):
        if true_counts[c] > 0:
            recalls[c] = matrix[c, c] / true_counts[c]
    return recalls


def per_class_f1(y_true, y_pred, class_count=CLASS_COUNT):
    """F1 = 2 TP / (2 TP + FP + FN), with TP true positives, FP false positives, FN false negatives."""
    matrix = confusion_matrix(y_true, y_pred, class_count)
    scores = np.zeros(class_count)
    for c in range(class_count):
        true_positives = matrix[c, c]
        false_positives = matrix[:, c].sum() - true_positives
        false_negatives = matrix[c, :].sum() - true_positives
        denominator = 2 * true_positives + false_positives + false_negatives
        if denominator > 0:
            scores[c] = 2 * true_positives / denominator
    return scores


def macro_f1(y_true, y_pred, class_count=CLASS_COUNT):
    return float(np.mean(per_class_f1(y_true, y_pred, class_count)))


def balanced_accuracy(y_true, y_pred, class_count=CLASS_COUNT):
    return float(np.mean(per_class_recall(y_true, y_pred, class_count)))


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def log_loss(y_true, probabilities, epsilon=1e-12):
    """Mean of -ln p(true class). probabilities has shape (days, 3)."""
    probabilities = np.clip(np.asarray(probabilities, dtype="float64"), epsilon, 1.0)
    picked = probabilities[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(picked)))


def classification_summary(y_true, y_pred):
    """All label metrics for one set of predictions, as a dictionary."""
    recalls = per_class_recall(y_true, y_pred)
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "accuracy": accuracy(y_true, y_pred),
        "recall_sell": float(recalls[0]),
        "recall_hold": float(recalls[1]),
        "recall_buy": float(recalls[2]),
    }
