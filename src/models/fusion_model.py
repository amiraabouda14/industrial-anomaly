"""
Fusion model combining Autoencoder and Transformer Encoder.
Leverages both reconstruction-based and attention-based anomaly detection.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
from typing import Tuple, Optional

from .autoencoder import Autoencoder
from .transformer_encoder import TransformerEncoder


class FusionModel(keras.Model):
    """
    Fusion model combining Autoencoder and Transformer Encoder.
    
    Strategy:
    1. Autoencoder detects point anomalies via reconstruction error
    2. Transformer detects contextual anomalies via attention patterns
    3. Fusion combines both for robust anomaly detection
    """
    
    def __init__(
        self,
        input_dim: int,
        sequence_length: int,
        autoencoder_config: dict = None,
        transformer_config: dict = None,
        fusion_weight: float = 0.5,
        name: str = 'fusion_model'
    ):
        """
        Initialize Fusion Model.
        
        Args:
            input_dim: Number of sensors (features)
            sequence_length: Length of time sequence
            autoencoder_config: Configuration dict for Autoencoder
            transformer_config: Configuration dict for Transformer
            fusion_weight: Weight for combining autoencoder score (transformer uses 1-weight)
            name: Model name
        """
        super().__init__(name=name)
        
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.fusion_weight = fusion_weight
        
        # Default configurations
        autoencoder_config = autoencoder_config or {
            'latent_dim': 8,
            'hidden_dims': [64, 32],
            'activation': 'relu'
        }
        
        transformer_config = transformer_config or {
            'd_model': 64,
            'n_heads': 4,
            'n_layers': 2,
            'd_ff': 256,
            'dropout': 0.1
        }
        
        # Initialize models
        self.autoencoder = Autoencoder(
            input_dim=input_dim * sequence_length,
            **autoencoder_config
        )
        
        self.transformer = TransformerEncoder(
            input_dim=input_dim,
            **transformer_config
        )
    
    def call(self, x, training=False):
        """
        Forward pass through fusion model.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
            training: Training flag
            
        Returns:
            fused_output: Combined representation
        """
        batch_size = tf.shape(x)[0]
        
        # Flatten for autoencoder
        x_flat = tf.reshape(x, (batch_size, -1))
        
        # Autoencoder processing
        ae_reconstruction = self.autoencoder(x_flat)
        ae_latent = self.autoencoder.encode(x_flat)
        
        # Transformer processing
        transformer_output = self.transformer(x, training=training)
        
        # For fusion output, we can project and combine
        fused = tf.concat([ae_latent, transformer_output[:, -1, :]], axis=1)
        
        return fused
    
    def compute_anomaly_scores(self, x) -> Tuple[np.ndarray, dict]:
        """
        Compute fused anomaly scores combining both models.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
            
        Returns:
            anomaly_scores: Combined anomaly scores
            component_scores: Dict with individual model scores
        """
        batch_size = tf.shape(x)[0]
        x_flat = tf.reshape(x, (batch_size, -1))
        
        # Autoencoder anomaly score (reconstruction error)
        ae_scores = self.autoencoder.reconstruction_error(x_flat)
        
        # Transformer anomaly score (attention-based)
        transformer_scores = self.transformer.anomaly_score_from_attention(x)
        
        # Normalize scores to [0, 1]
        ae_scores_norm = (ae_scores - ae_scores.min()) / (ae_scores.max() - ae_scores.min() + 1e-10)
        transformer_scores_norm = (transformer_scores - transformer_scores.min()) / (
            transformer_scores.max() - transformer_scores.min() + 1e-10
        )
        
        # Fused score
        fused_scores = (
            self.fusion_weight * ae_scores_norm +
            (1 - self.fusion_weight) * transformer_scores_norm
        )
        
        component_scores = {
            'autoencoder': ae_scores_norm,
            'transformer': transformer_scores_norm,
            'autoencoder_raw': ae_scores,
            'transformer_raw': transformer_scores
        }
        
        return fused_scores, component_scores
    
    def predict_anomalies(self, x, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary anomaly labels.
        
        Args:
            x: Input tensor
            threshold: Anomaly score threshold
            
        Returns:
            Binary anomaly predictions (1=anomaly, 0=normal)
        """
        scores, _ = self.compute_anomaly_scores(x)
        return (scores > threshold).astype(int)
    
    def get_attention_heatmap(self, x):
        """
        Get attention heatmap for interpretability.
        
        Args:
            x: Input tensor
            
        Returns:
            Attention weights from Transformer
        """
        return self.transformer.get_attention_weights(x)
    
    def get_reconstruction(self, x):
        """
        Get Autoencoder reconstruction.
        
        Args:
            x: Input tensor
            
        Returns:
            Reconstructed input
        """
        batch_size = tf.shape(x)[0]
        x_flat = tf.reshape(x, (batch_size, -1))
        reconstruction_flat = self.autoencoder(x_flat)
        reconstruction = tf.reshape(reconstruction_flat, tf.shape(x))
        return reconstruction.numpy()
    
    def get_latent_representation(self, x):
        """
        Get latent representations from both models.
        
        Args:
            x: Input tensor
            
        Returns:
            Dict with latent representations
        """
        batch_size = tf.shape(x)[0]
        x_flat = tf.reshape(x, (batch_size, -1))
        
        ae_latent = self.autoencoder.encode(x_flat).numpy()
        transformer_output = self.transformer(x).numpy()
        
        return {
            'autoencoder_latent': ae_latent,
            'transformer_output': transformer_output
        }
    
    def save_model(self, path: str):
        """Save model weights and configuration."""
        self.autoencoder.save_weights(f'{path}/autoencoder')
        self.transformer.save_weights(f'{path}/transformer')
        
        config = {
            'input_dim': self.input_dim,
            'sequence_length': self.sequence_length,
            'fusion_weight': self.fusion_weight,
            'autoencoder_config': self.autoencoder.get_config(),
            'transformer_config': self.transformer.get_config()
        }
        
        import json
        with open(f'{path}/config.json', 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def load_model(cls, path: str):
        """Load model from saved weights and configuration."""
        import json
        
        with open(f'{path}/config.json', 'r') as f:
            config = json.load(f)
        
        # Create model
        model = cls(
            input_dim=config['input_dim'],
            sequence_length=config['sequence_length'],
            fusion_weight=config['fusion_weight'],
            autoencoder_config=config.get('autoencoder_config'),
            transformer_config=config.get('transformer_config')
        )
        
        # Load weights
        model.autoencoder.load_weights(f'{path}/autoencoder')
        model.transformer.load_weights(f'{path}/transformer')
        
        return model
    
    def get_config(self):
        """Get model configuration."""
        return {
            'input_dim': self.input_dim,
            'sequence_length': self.sequence_length,
            'fusion_weight': self.fusion_weight
        }
