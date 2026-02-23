import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import time

def calculate_metrics(y_true, y_pred_scores, threshold):
    """
    Calculates standard anomaly detection metrics.
    y_true: Ground truth labels (1 for anomaly, 0 for normal)
    y_pred_scores: Anomaly scores (reconstruction error)
    threshold: Error threshold for classification
    """
    y_pred = (y_pred_scores > threshold).astype(int)
    
    metrics = {
        "AUC": roc_auc_score(y_true, y_pred_scores),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Confusion Matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    return metrics

def benchmark_inference(detector, sample_window, n_loops=100):
    """
    Benchmarks inference speed.
    """
    times = []
    for _ in range(n_loops):
        start = time.time()
        detector.predict(sample_window)
        end = time.time()
        times.append((end - start) * 1000) # ms
    
    avg_latency = np.mean(times)
    return avg_latency
