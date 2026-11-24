#one evaluation function for every model

from sklearn.metrics import average_precision_score, confusion_matrix


#y_prob is the predicted fraud probabilities
def evaluate(y_true, y_prob, threshold=0.5):

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    recall = tp / (tp + fn) if tp + fn else 0.0 #caught fraud
    precision = tp / (tp + fp) if tp + fp else 0.0 #alerts for real fraud
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "false_negative_rate": 1 - recall,
        "false_alert_rate": 1 - precision,
        "specificity": tn / (tn + fp),
        "pr_auc": average_precision_score(y_true, y_prob),  #uses probabilities not threshold
    }
