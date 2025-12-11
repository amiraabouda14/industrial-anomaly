"""
Evaluation metrics for anomaly detection models.
Includes standard classification metrics and anomaly-specific measures.
"""

import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, pr_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from typing import Dict, Tuple


class AnomalyDetectionMetrics:
    """
    Compute comprehensive metrics for anomaly detection.
    """
    
    @staticmethod
    def compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Compute all anomaly detection metrics.
        
        Args:
            y_true: Ground truth labels (0=normal, 1=anomaly)
            y_pred: Predicted labels
            y_scores: Anomaly scores (for ROC/PR curves)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Classification metrics
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # ROC and PR metrics (if scores provided)
        if y_scores is not None:
            metrics['auc_roc'] = roc_auc_score(y_true, y_scores)
            metrics['auc_pr'] = pr_auc_score(y_true, y_scores)
        
        return metrics
    
    @staticmethod
    def optimal_threshold(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        metric: str = 'f1'
    ) -> Tuple[float, float]:
        """
        Find optimal threshold for classification.
        
        Args:
            y_true: Ground truth labels
            y_scores: Anomaly scores
            metric: Metric to optimize: 'f1', 'precision', 'recall'
            
        Returns:
            (optimal_threshold, optimal_metric_value)
        """
        best_threshold = 0
        best_value = 0
        
        # Try different thresholds
        for threshold in np.arange(0, 1, 0.01):
            y_pred = (y_scores > threshold).astype(int)
            
            if metric == 'f1':
                value = f1_score(y_true, y_pred, zero_division=0)
            elif metric == 'precision':
                value = precision_score(y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                value = recall_score(y_true, y_pred, zero_division=0)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            if value > best_value:
                best_value = value
                best_threshold = threshold
        
        return best_threshold, best_value
    
    @staticmethod
    def detection_delay(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """
        Compute average detection delay (timesteps before detection).
        Useful for anomaly detection in time-series.
        
        Args:
            y_true: Ground truth (1D time-series)
            y_pred: Predictions
            
        Returns:
            Average detection delay
        """
        # Find first anomaly in true labels
        true_anomaly_idx = np.where(y_true == 1)[0]
        if len(true_anomaly_idx) == 0:
            return 0
        
        first_true_anomaly = true_anomaly_idx[0]
        
        # Find first prediction of anomaly
        pred_anomaly_idx = np.where(y_pred == 1)[0]
        if len(pred_anomaly_idx) == 0:
            return len(y_true)  # Maximum delay if no detection
        
        first_pred_anomaly = pred_anomaly_idx[0]
        
        # Delay is positive if prediction is after true anomaly
        delay = max(0, first_pred_anomaly - first_true_anomaly)
        return delay


class ReconstructionErrorMetrics:
    """
    Metrics specific to reconstruction-based anomaly detection.
    """
    
    @staticmethod
    def mean_absolute_error(x_original: np.ndarray, x_reconstructed: np.ndarray) -> float:
        """Compute MAE."""
        return np.mean(np.abs(x_original - x_reconstructed))
    
    @staticmethod
    def mean_squared_error(x_original: np.ndarray, x_reconstructed: np.ndarray) -> float:
        """Compute MSE."""
        return np.mean((x_original - x_reconstructed) ** 2)
    
    @staticmethod
    def mean_absolute_percentage_error(x_original: np.ndarray, x_reconstructed: np.ndarray) -> float:
        """Compute MAPE."""
        return np.mean(np.abs((x_original - x_reconstructed) / (np.abs(x_original) + 1e-10))) * 100
    
    @staticmethod
    def reconstruction_error_stats(
        reconstruction_errors: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute statistics of reconstruction errors.
        
        Args:
            reconstruction_errors: Array of error values
            
        Returns:
            Dictionary of statistics
        """
        return {
            'mean': np.mean(reconstruction_errors),
            'std': np.std(reconstruction_errors),
            'min': np.min(reconstruction_errors),
            'max': np.max(reconstruction_errors),
            'median': np.median(reconstruction_errors),
            'p25': np.percentile(reconstruction_errors, 25),
            'p75': np.percentile(reconstruction_errors, 75),
            'p95': np.percentile(reconstruction_errors, 95),
            'p99': np.percentile(reconstruction_errors, 99)
        }


def evaluate_anomaly_detector(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    percentile_threshold: int = 95
) -> Dict:
    """
    Comprehensive evaluation of anomaly detector.
    
    Args:
        y_true: Ground truth labels
        y_scores: Anomaly scores
        percentile_threshold: Percentile for threshold selection
        
    Returns:
        Dictionary with all metrics
    """
    # Find optimal threshold
    threshold = np.percentile(y_scores, percentile_threshold)
    y_pred = (y_scores > threshold).astype(int)
    
    # Compute metrics
    metrics = AnomalyDetectionMetrics.compute_metrics(y_true, y_pred, y_scores)
    
    # Add threshold and percentile info
    metrics['threshold'] = threshold
    metrics['percentile_threshold'] = percentile_threshold
    
    return metrics
