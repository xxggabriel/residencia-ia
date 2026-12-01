"""Fixed-vocabulary quality with explicit support and undefined ranking scores."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def quality(labels, probabilities, classes, **keys):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float).reshape((-1, classes))
    predictions = probabilities.argmax(axis=1)
    matrix = np.bincount(labels * classes + predictions, minlength=classes**2).reshape(classes, classes)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = matrix.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(classes), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(classes), where=support + predicted > 0)
    count = len(labels)
    per_class, confusions = [], []
    for label in range(classes):
        ap = auc = None
        if 0 < support[label] < count:
            target = labels == label
            score = probabilities[:, label]
            ap = float(average_precision_score(target, score))
            auc = float(roc_auc_score(target, score))
        per_class.append(
            {
                **keys,
                "label": label,
                "support": int(support[label]),
                "precision": float(precision[label]),
                "recall": float(recall[label]),
                "f1": float(f1[label]),
                "average_precision": ap,
                "roc_auc": auc,
            }
        )
        for prediction in range(classes):
            value = matrix[label, prediction]
            confusions.append(
                {
                    **keys,
                    "label": label,
                    "prediction": prediction,
                    "count": int(value),
                    "normalized": float(value / support[label]) if support[label] else None,
                }
            )
    metrics = {
        **keys,
        "support": count,
        "errors": int(count - tp.sum()),
        "accuracy": float(tp.sum() / count) if count else None,
        "macro_precision": float(precision.mean()) if count else None,
        "macro_recall": float(recall.mean()) if count else None,
        "macro_f1": float(f1.mean()) if count else None,
        "balanced_accuracy": float(recall[support > 0].mean()) if count else None,
    }
    for key in ("average_precision", "roc_auc"):
        valid = [row[key] for row in per_class if row[key] is not None]
        metrics[key] = float(np.mean(valid)) if valid else None
        metrics[f"{key}_classes"] = len(valid)
    correct = probabilities[np.arange(count), labels]
    metrics["log_loss"] = float(-np.log(np.maximum(correct, 1e-15)).mean()) if count else None
    metrics["brier"] = float(np.mean((probabilities**2).sum(axis=1) - 2 * correct + 1)) if count else None
    return metrics, per_class, confusions
