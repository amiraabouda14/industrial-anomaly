"""
Training script for the Anomaly Detection model.
Trains Autoencoder, Transformer, and Fusion models on sensor data.
"""

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
import tensorflow as tf
from tensorflow import keras
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import Autoencoder, TransformerEncoder, FusionModel
from data import CMAPSSLoader


def setup_logging(log_file: str = 'training.log'):
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_data(config: dict):
    """Prepare training and test data."""
    logger = logging.getLogger(__name__)
    logger.info("Loading dataset...")
    
    loader = CMAPSSLoader(data_path=config['data']['data_path'])
    
    # Get normal data for unsupervised training
    X_normal = loader.get_normal_data(
        dataset_name=config['data']['dataset_name'],
        sequence_length=config['data']['sequence_length'],
        normalize=config['data']['normalize'],
        rul_threshold=config['data']['rul_threshold']
    )
    
    # Split into train and validation
    split_idx = int(len(X_normal) * (1 - config['data']['validation_split']))
    X_train = X_normal[:split_idx]
    X_val = X_normal[split_idx:]
    
    # Get test data with labels
    _, _, X_test, y_test = loader.prepare_train_test(
        dataset_name=config['data']['dataset_name'],
        sequence_length=config['data']['sequence_length'],
        normalize=config['data']['normalize'],
        rul_threshold=config['data']['rul_threshold']
    )
    
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Validation data shape: {X_val.shape}")
    logger.info(f"Test data shape: {X_test.shape}")
    logger.info(f"Anomaly percentage in test: {y_test.mean()*100:.2f}%")
    
    return X_train, X_val, X_test, y_test


def train_autoencoder(X_train: np.ndarray, X_val: np.ndarray, config: dict):
    """Train Autoencoder model."""
    logger = logging.getLogger(__name__)
    logger.info("Training Autoencoder...")
    
    # Flatten for autoencoder
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    
    # Create model
    ae_config = config['model']['autoencoder']
    ae_config['input_dim'] = X_train_flat.shape[1]
    
    model = Autoencoder(**ae_config)
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['training']['learning_rate']),
        loss=config['training']['loss']
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config['training']['early_stopping_patience'],
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=config['training']['lr_decay_factor'],
            patience=10,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train
    history = model.fit(
        X_train_flat, X_train_flat,
        validation_data=(X_val_flat, X_val_flat),
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    logger.info("Autoencoder training completed")
    return model, history


def train_transformer(X_train: np.ndarray, X_val: np.ndarray, config: dict):
    """Train Transformer Encoder model."""
    logger = logging.getLogger(__name__)
    logger.info("Training Transformer Encoder...")
    
    # Create model
    tf_config = config['model']['transformer']
    model = TransformerEncoder(**tf_config)
    
    # Compile with a dummy loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['training']['learning_rate']),
        loss='mse'
    )
    
    # For transformer, we can use reconstruction loss
    class ReconstructionLoss(keras.losses.Loss):
        def call(self, y_true, y_pred):
            # y_pred is the encoded representation
            # For now, just minimize variance (unsupervised)
            return tf.reduce_mean(tf.square(y_pred))
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['training']['learning_rate']),
        loss=ReconstructionLoss()
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config['training']['early_stopping_patience'],
            restore_best_weights=True
        )
    ]
    
    # Train (this is simplified; in practice, you'd use reconstruction loss)
    history = model.fit(
        X_train, X_train,  # Self-supervised
        validation_data=(X_val, X_val),
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    logger.info("Transformer training completed")
    return model, history


def train_fusion_model(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: dict
):
    """Train Fusion model combining both architectures."""
    logger = logging.getLogger(__name__)
    logger.info("Training Fusion Model...")
    
    sequence_length = config['data']['sequence_length']
    input_dim = config['model']['transformer']['input_dim']
    
    # Create fusion model
    model = FusionModel(
        input_dim=input_dim,
        sequence_length=sequence_length,
        autoencoder_config=config['model']['autoencoder'],
        transformer_config=config['model']['transformer'],
        fusion_weight=config['fusion']['fusion_weight']
    )
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['training']['learning_rate']),
        loss='mse'
    )
    
    # For demonstration, train with dummy loss
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config['training']['early_stopping_patience'],
            restore_best_weights=True
        )
    ]
    
    history = model.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    logger.info("Fusion model training completed")
    
    # Evaluate on test set
    scores, components = model.compute_anomaly_scores(X_test)
    
    # Compute metrics
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    
    threshold = np.percentile(scores, 95)  # 95th percentile threshold
    predictions = (scores > threshold).astype(int)
    
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, scores)
    
    logger.info(f"\nTest Set Performance:")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall: {recall:.4f}")
    logger.info(f"  F1-Score: {f1:.4f}")
    logger.info(f"  AUC-ROC: {auc:.4f}")
    
    return model, history


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train anomaly detection model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to configuration file')
    parser.add_argument('--output', type=str, default='results/models/',
                        help='Output directory for models')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(str(output_dir / 'training.log'))
    logger.info(f"Starting training with config: {args.config}")
    
    # Load configuration
    config = load_config(args.config)
    
    # Prepare data
    X_train, X_val, X_test, y_test = prepare_data(config)
    
    # Train models
    ae_model, ae_history = train_autoencoder(X_train, X_val, config)
    tf_model, tf_history = train_transformer(X_train, X_val, config)
    fusion_model, fusion_history = train_fusion_model(X_train, X_val, X_test, y_test, config)
    
    # Save models
    if config['output']['save_model']:
        logger.info("Saving models...")
        ae_model.save(str(output_dir / 'autoencoder.h5'))
        tf_model.save(str(output_dir / 'transformer.h5'))
        fusion_model.save_model(str(output_dir / 'fusion_model'))
        logger.info(f"Models saved to {output_dir}")
    
    logger.info("Training completed!")


if __name__ == '__main__':
    main()
