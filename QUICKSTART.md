# Quick Start Guide - Industrial Anomaly Detection

## 5-Minute Setup

### 1. Install Dependencies

```bash
# Clone/navigate to project
cd industrial-anomaly

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install package in development mode
pip install -e .
```

### 2. Download Dataset

For NASA CMAPSS dataset:

1. Visit: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostics-center-of-excellence/
2. Download `CMAPSSData.zip`
3. Extract to `data/raw/cmapss/`

Expected structure:

```
data/raw/cmapss/
├── FD001_train.txt
├── FD001_test.txt
├── FD001_RUL.txt
├── FD002_train.txt
├── FD002_test.txt
├── FD002_RUL.txt
... (FD003, FD004 similarly)
```

### 3. Train Model

```bash
# Train with default configuration
python src/training/train.py --config configs/default.yaml --output results/experiment_1

# Or with custom config
python src/training/train.py --config configs/custom_experiment.yaml
```

### 4. View Results

Results will be saved to `results/` directory with:

- Trained models
- Training logs
- Evaluation metrics
- Visualizations

---

## Using the Framework Programmatically

### Example 1: Load and Prepare Data

```python
from src.data import CMAPSSLoader
import numpy as np

# Initialize loader
loader = CMAPSSLoader(data_path='data/raw/cmapss/')

# Load and prepare data
X_train, y_train, X_test, y_test = loader.prepare_train_test(
    dataset_name='FD001',
    sequence_length=30,
    normalize=True,
    rul_threshold=30
)

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")
```

### Example 2: Train and Evaluate Model

```python
from src.models import FusionModel
import tensorflow as tf

# Create fusion model
model = FusionModel(
    input_dim=21,              # Number of sensors
    sequence_length=30,        # Time window
    autoencoder_config={
        'latent_dim': 8,
        'hidden_dims': [64, 32]
    },
    transformer_config={
        'd_model': 64,
        'n_heads': 4,
        'n_layers': 2
    }
)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss='mse'
)

# Train on normal data only (unsupervised)
history = model.fit(
    X_train, X_train,
    validation_split=0.1,
    epochs=50,
    batch_size=32
)

# Generate anomaly scores
scores, components = model.compute_anomaly_scores(X_test)

print(f"Anomaly scores range: [{scores.min():.3f}, {scores.max():.3f}]")
print(f"Autoencoder contribution: {components['autoencoder'].mean():.3f}")
print(f"Transformer contribution: {components['transformer'].mean():.3f}")
```

### Example 3: Anomaly Detection with Threshold

```python
from src.evaluation import AnomalyDetectionMetrics
import numpy as np

# Compute scores
scores, _ = model.compute_anomaly_scores(X_test)

# Find optimal threshold
threshold, f1 = AnomalyDetectionMetrics.optimal_threshold(
    y_test, scores, metric='f1'
)

# Make predictions
predictions = (scores > threshold).astype(int)

# Evaluate
metrics = AnomalyDetectionMetrics.compute_metrics(y_test, predictions, scores)
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
print(f"F1-Score: {metrics['f1_score']:.4f}")
print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
```

### Example 4: SHAP-based Interpretation

```python
import shap
import matplotlib.pyplot as plt

# Get a sample with anomaly
anomaly_idx = np.where(predictions == 1)[0][0]
sample = X_test[anomaly_idx:anomaly_idx+1]

# Get reconstruction from autoencoder
reconstruction = model.get_reconstruction(sample)
reconstruction_error = np.abs(sample - reconstruction)[0]

# Visualize which sensors contributed most to anomaly
top_sensors = np.argsort(reconstruction_error.mean(axis=0))[-5:]  # Top 5

fig, axes = plt.subplots(1, len(top_sensors), figsize=(15, 4))
for idx, sensor_id in enumerate(top_sensors):
    axes[idx].plot(sample[0, :, sensor_id], label='Original', marker='o')
    axes[idx].plot(reconstruction[0, :, sensor_id], label='Reconstructed', marker='x')
    axes[idx].set_title(f'Sensor {sensor_id+1}')
    axes[idx].legend()
    axes[idx].grid(True)

plt.tight_layout()
plt.savefig('results/anomaly_explanation.png', dpi=150)
```

### Example 5: Get Attention Heatmap

```python
# Get attention weights from Transformer
attention_weights = model.get_attention_heatmap(X_test[:1])

# attention_weights is list of attention matrices from each layer
# Shape: (batch_size, n_heads, seq_len, seq_len)

fig, axes = plt.subplots(1, 4, figsize=(15, 3))

layer_idx = 0
head_idx = 0
attn = attention_weights[layer_idx][0, head_idx].numpy()

im = axes[0].imshow(attn, cmap='viridis')
axes[0].set_title(f'Layer {layer_idx}, Head {head_idx}')
axes[0].set_xlabel('Key Position')
axes[0].set_ylabel('Query Position')
plt.colorbar(im, ax=axes[0])

plt.tight_layout()
plt.savefig('results/attention_heatmap.png', dpi=150)
```

---

## Configuration Tips

### For Faster Training

```yaml
# configs/fast_config.yaml
model:
  autoencoder:
    hidden_dims: [32] # Reduce layers
    latent_dim: 4

  transformer:
    d_model: 32 # Smaller dimension
    n_heads: 2
    n_layers: 1 # Fewer layers
    d_ff: 128

training:
  batch_size: 64 # Larger batches
  epochs: 30 # Fewer epochs
  learning_rate: 0.005 # Higher learning rate
```

### For Better Accuracy

```yaml
# configs/accurate_config.yaml
model:
  autoencoder:
    hidden_dims: [128, 64, 32] # More layers
    latent_dim: 16

  transformer:
    d_model: 128
    n_heads: 8
    n_layers: 4
    d_ff: 512

training:
  batch_size: 16
  epochs: 200
  learning_rate: 0.0001
  early_stopping_patience: 30
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'src'"

**Solution**: Make sure you're running from project root and have installed the package:

```bash
cd industrial-anomaly
pip install -e .
python src/training/train.py ...
```

### Issue: Out of Memory During Training

**Solution**: Reduce batch size and model dimensions:

```bash
# In config file
training:
  batch_size: 16  # Reduce from 32

model:
  transformer:
    d_model: 32   # Reduce from 64
    n_layers: 1   # Reduce from 2
```

### Issue: Poor Anomaly Detection Performance

**Possible solutions**:

1. Increase `rul_threshold` to include more training samples in "normal" class
2. Adjust `fusion_weight` to balance autoencoder vs transformer
3. Try different `sequence_length` values
4. Ensure data is properly normalized

---

## Next Steps

1. **Explore Notebooks**: Check `notebooks/` for detailed examples
2. **Custom Data**: Modify `CMAPSSLoader` to load your own datasets
3. **Model Tuning**: Experiment with hyperparameters in `configs/`
4. **Production Deployment**: Use `model.save_model()` and `FusionModel.load_model()`

---

For detailed documentation, see [README.md](README.md)
