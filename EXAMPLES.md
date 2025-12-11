# Industrial Anomaly Detection - Demo & Usage Examples

This document provides practical examples and demonstrations of the framework.

## Example 1: Basic Anomaly Detection Workflow

```python
# Step 1: Import required modules
from src.data import CMAPSSLoader
from src.models import FusionModel
from src.evaluation import AnomalyDetectionMetrics, evaluate_anomaly_detector
import numpy as np
import tensorflow as tf

# Step 2: Load and prepare data
loader = CMAPSSLoader(data_path='data/raw/cmapss/')
X_train, y_train, X_test, y_test = loader.prepare_train_test(
    dataset_name='FD001',
    sequence_length=30,
    normalize=True,
    rul_threshold=30
)

# Step 3: Create fusion model
model = FusionModel(
    input_dim=21,
    sequence_length=30,
    autoencoder_config={'latent_dim': 8, 'hidden_dims': [64, 32]},
    transformer_config={'d_model': 64, 'n_heads': 4, 'n_layers': 2},
    fusion_weight=0.5
)

# Step 4: Compile and train
model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
history = model.fit(X_train, X_train, validation_split=0.1, epochs=50, batch_size=32)

# Step 5: Generate anomaly scores
scores, components = model.compute_anomaly_scores(X_test)

# Step 6: Evaluate performance
metrics = evaluate_anomaly_detector(y_test, scores, percentile_threshold=95)
print(f"F1-Score: {metrics['f1_score']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
```

## Example 2: Analyzing Component Contributions

```python
# Understand how much each model contributes to anomaly scores
scores, components = model.compute_anomaly_scores(X_test)

print("Model Contributions Analysis:")
print(f"Autoencoder scores - Mean: {components['autoencoder'].mean():.3f}, Std: {components['autoencoder'].std():.3f}")
print(f"Transformer scores - Mean: {components['transformer'].mean():.3f}, Std: {components['transformer'].std():.3f}")

# Compare detected vs missed anomalies
detected = np.where((scores > 0.5) & (y_test == 1))[0]
missed = np.where((scores <= 0.5) & (y_test == 1))[0]

print(f"\nDetected anomalies: {len(detected)}")
print(f"Missed anomalies: {len(missed)}")
```

## Example 3: Feature Importance via Reconstruction Error

```python
import matplotlib.pyplot as plt

# Get reconstructions
X_test_flat = X_test.reshape(X_test.shape[0], -1)
reconstructions_flat = model.autoencoder(X_test_flat).numpy()
reconstructions = reconstructions_flat.reshape(X_test.shape)

# Compute per-sensor reconstruction error
reconstruction_errors = np.abs(X_test - reconstructions)
sensor_importance = reconstruction_errors.mean(axis=(0, 1))  # Average over samples and time

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(1, 22), sensor_importance)
ax.set_xlabel('Sensor ID')
ax.set_ylabel('Avg Reconstruction Error')
ax.set_title('Sensor Importance in Anomaly Detection')
plt.tight_layout()
plt.savefig('results/sensor_importance.png', dpi=150)
```

## Example 4: Time-Series Anomaly Detection

```python
# Visualize anomaly detection over time for a specific engine unit
sample_engine_idx = 0
scores_over_time = scores  # If this is from a single engine

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

# Plot anomaly scores over time
ax1.plot(scores_over_time, label='Anomaly Score')
ax1.axhline(y=0.5, color='r', linestyle='--', label='Threshold')
ax1.fill_between(range(len(scores_over_time)), 0, 1,
                  where=scores_over_time > 0.5, alpha=0.3, color='red', label='Detected Anomaly')
ax1.set_ylabel('Anomaly Score')
ax1.legend()
ax1.grid(True)

# Plot specific sensor over time (e.g., Sensor 1)
sensor_data = X_test[0, :, 0]  # First sample, all timesteps, sensor 0
ax2.plot(sensor_data, marker='o', label='Sensor 1 (Turbine Temp)')
ax2.set_xlabel('Time (cycles)')
ax2.set_ylabel('Sensor Value')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('results/time_series_anomaly.png', dpi=150)
```

## Example 5: Attention Weight Visualization

```python
# Get attention weights from Transformer component
attention_weights = model.get_attention_heatmap(X_test[:5])

# Visualize attention from first layer, first head
fig, axes = plt.subplots(1, 5, figsize=(15, 3))

for sample_idx in range(5):
    attn = attention_weights[0][sample_idx, 0].numpy()  # Layer 0, Head 0

    im = axes[sample_idx].imshow(attn, cmap='viridis', aspect='auto')
    axes[sample_idx].set_title(f'Sample {sample_idx}')
    axes[sample_idx].set_xlabel('Key Position')
    if sample_idx == 0:
        axes[sample_idx].set_ylabel('Query Position')

plt.colorbar(im, ax=axes[-1], label='Attention Weight')
plt.tight_layout()
plt.savefig('results/attention_analysis.png', dpi=150)
```

## Example 6: ROC and Precision-Recall Curves

```python
from sklearn.metrics import roc_curve, precision_recall_curve

# Compute curves
fpr, tpr, _ = roc_curve(y_test, scores)
precision_vals, recall_vals, _ = precision_recall_curve(y_test, scores)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# ROC Curve
ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {metrics["auc_roc"]:.3f}')
ax1.plot([0, 1], [0, 1], 'k--', linewidth=1)
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.set_title('ROC Curve')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Precision-Recall Curve
ax2.plot(recall_vals, precision_vals, 'r-', linewidth=2, label=f'AUC-PR = {metrics["auc_pr"]:.3f}')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_title('Precision-Recall Curve')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/roc_pr_curves.png', dpi=150)
```

## Example 7: Comparing Different Datasets

```python
# Compare performance across multiple CMAPSS datasets
datasets = ['FD001', 'FD002', 'FD003', 'FD004']
results = {}

for dataset_name in datasets:
    # Load and prepare data
    X_test_data, y_test_data = loader.load_dataset(dataset_name)[1]
    # ... prepare sequences, normalize, etc.

    # Get predictions
    scores_data, _ = model.compute_anomaly_scores(X_test_data)

    # Evaluate
    metrics_data = evaluate_anomaly_detector(y_test_data, scores_data)
    results[dataset_name] = metrics_data

# Plot comparison
import pandas as pd

df = pd.DataFrame({
    'Dataset': list(results.keys()),
    'F1-Score': [results[d]['f1_score'] for d in datasets],
    'Precision': [results[d]['precision'] for d in datasets],
    'Recall': [results[d]['recall'] for d in datasets]
})

fig, ax = plt.subplots(figsize=(10, 5))
df.set_index('Dataset').plot(kind='bar', ax=ax)
ax.set_ylabel('Metric Value')
ax.set_title('Performance Across CMAPSS Datasets')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('results/dataset_comparison.png', dpi=150)
```

## Example 8: Threshold Selection and Sensitivity Analysis

```python
# Analyze performance at different thresholds
thresholds = np.arange(0, 1, 0.05)
f1_scores = []
precisions = []
recalls = []

for threshold in thresholds:
    y_pred_threshold = (scores > threshold).astype(int)

    f1 = AnomalyDetectionMetrics().compute_metrics(y_test, y_pred_threshold)['f1_score']
    precision = AnomalyDetectionMetrics().compute_metrics(y_test, y_pred_threshold)['precision']
    recall = AnomalyDetectionMetrics().compute_metrics(y_test, y_pred_threshold)['recall']

    f1_scores.append(f1)
    precisions.append(precision)
    recalls.append(recall)

# Plot sensitivity
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(thresholds, f1_scores, marker='o', label='F1-Score')
ax.plot(thresholds, precisions, marker='s', label='Precision')
ax.plot(thresholds, recalls, marker='^', label='Recall')
ax.set_xlabel('Anomaly Threshold')
ax.set_ylabel('Metric Value')
ax.set_title('Sensitivity Analysis: Performance vs Threshold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/threshold_sensitivity.png', dpi=150)
```

## Example 9: Model Persistence

```python
# Save trained model
model.save_model('results/final_model')

# Load model later
from src.models import FusionModel
loaded_model = FusionModel.load_model('results/final_model')

# Use loaded model for inference
new_scores, new_components = loaded_model.compute_anomaly_scores(X_test)
```

## Example 10: Custom Anomaly Labeling

```python
from src.data import CMAPSSAnomalyLabeler

# Using RUL-based labeling (default)
y_rul = CMAPSSAnomalyLabeler.rul_based(y_test_rul, threshold=30)

# Using degradation-based labeling
y_degradation = CMAPSSAnomalyLabeler.degradation_based(y_test_rul, severity_threshold=0.3)

# Using progressive labeling (early warning)
y_progressive = CMAPSSAnomalyLabeler.progressive_labeling(y_test_rul, num_classes=3)

print(f"RUL-based anomalies: {y_rul.sum()}")
print(f"Degradation-based anomalies: {y_degradation.sum()}")
print(f"Progressive warnings: {(y_progressive > 0).sum()}")
```

---

## Tips and Best Practices

1. **Data Normalization**: Always normalize input data for better model convergence
2. **Sequence Length**: Experiment with 20-50 timesteps depending on your domain
3. **Model Fusion**: Adjust `fusion_weight` (0-1) to balance both models
4. **Threshold Tuning**: Use validation data to find optimal threshold for your use case
5. **Early Stopping**: Monitor validation loss to prevent overfitting
6. **Batch Size**: Larger batches (64-128) for more stable gradients on large datasets
7. **Learning Rate**: Start with 0.001 and adjust based on training curves

For more details, refer to [README.md](README.md) and [QUICKSTART.md](QUICKSTART.md).
