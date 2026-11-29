
#shared threshold pick highest F1 on the validation

import numpy as np

from sklearn.metrics import precision_recall_curve
 
 
def pick_threshold(y_val, val_probs):
    #precision and recall for all thresholds
    precision, recall, thresholds = precision_recall_curve(y_val, val_probs)

    #last precision/recall pair has no threshold
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = np.argmax(f1)

    #threshold, validation F1
    return thresholds[best], f1[best]         
 