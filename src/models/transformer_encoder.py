"""
Transformer encoder model for time-series anomaly detection.
Captures temporal dependencies and sensor correlations via multi-head attention.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np


class PositionalEncoding(layers.Layer):
    """
    Positional encoding layer for Transformer.
    Encodes absolute position information into the model.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Dimensionality of model
            max_len: Maximum sequence length
        """
        super().__init__()
        self.d_model = d_model
        
        # Create position encoding
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(
            np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)
        )
        
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = tf.constant(pe[np.newaxis, :], dtype=tf.float32)
    
    def call(self, x):
        """Add positional encoding to input."""
        return x + self.pe[:, :tf.shape(x)[1], :]


class MultiHeadAttention(layers.Layer):
    """Multi-head attention layer."""
    
    def __init__(self, d_model: int, n_heads: int):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Model dimensionality
            n_heads: Number of attention heads
        """
        super().__init__()
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.q_linear = layers.Dense(d_model)
        self.k_linear = layers.Dense(d_model)
        self.v_linear = layers.Dense(d_model)
        self.out_linear = layers.Dense(d_model)
    
    def split_heads(self, x, batch_size):
        """Split into multiple heads."""
        x = tf.reshape(x, (batch_size, -1, self.n_heads, self.d_k))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, q, k, v, mask=None):
        """Compute multi-head attention."""
        batch_size = tf.shape(q)[0]
        
        # Linear transformations
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)
        
        # Split into heads
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        # Scaled dot-product attention
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.d_k, tf.float32))
        
        if mask is not None:
            scores += (mask * -1e9)
        
        attention_weights = tf.nn.softmax(scores, axis=-1)
        output = tf.matmul(attention_weights, v)
        
        # Concatenate heads
        output = tf.transpose(output, perm=[0, 2, 1, 3])
        output = tf.reshape(output, (batch_size, -1, self.d_model))
        
        # Final linear transformation
        output = self.out_linear(output)
        
        return output, attention_weights


class FeedForward(layers.Layer):
    """Feed-forward network in Transformer."""
    
    def __init__(self, d_model: int, d_ff: int):
        """
        Initialize feed-forward network.
        
        Args:
            d_model: Model dimensionality
            d_ff: Feed-forward dimensionality
        """
        super().__init__()
        self.dense1 = layers.Dense(d_ff, activation='relu')
        self.dense2 = layers.Dense(d_model)
    
    def call(self, x):
        """Forward pass."""
        return self.dense2(self.dense1(x))


class TransformerEncoderBlock(layers.Layer):
    """Single Transformer encoder block with self-attention and feed-forward."""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize Transformer encoder block.
        
        Args:
            d_model: Model dimensionality
            n_heads: Number of attention heads
            d_ff: Feed-forward dimensionality
            dropout: Dropout rate
        """
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
    
    def call(self, x, training=False, mask=None):
        """Forward pass with residual connections."""
        # Self-attention
        attn_output, attn_weights = self.attention(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        x = self.norm1(x + attn_output)
        
        # Feed-forward
        ff_output = self.feed_forward(x)
        ff_output = self.dropout2(ff_output, training=training)
        x = self.norm2(x + ff_output)
        
        return x, attn_weights


class TransformerEncoder(Model):
    """
    Transformer Encoder for time-series anomaly detection.
    
    Captures temporal patterns and sensor correlations via
    multi-head attention mechanisms.
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 5000,
        name: str = 'transformer_encoder'
    ):
        """
        Initialize Transformer Encoder.
        
        Args:
            input_dim: Input dimension (number of sensors)
            d_model: Model dimensionality
            n_heads: Number of attention heads
            n_layers: Number of encoder layers
            d_ff: Feed-forward dimensionality
            dropout: Dropout rate
            max_len: Maximum sequence length
            name: Model name
        """
        super().__init__(name=name)
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        
        # Input projection
        self.input_projection = layers.Dense(d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # Transformer encoder blocks
        self.encoder_blocks = [
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ]
        
        self.dropout = layers.Dropout(dropout)
    
    def call(self, x, training=False, return_attention=False):
        """
        Forward pass through Transformer Encoder.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            training: Training flag for dropout
            return_attention: If True, return attention weights
            
        Returns:
            output: Encoded representation
            attention_weights: (optional) Attention weights from each layer
        """
        # Project input to model dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        x = self.dropout(x, training=training)
        
        # Pass through encoder blocks
        attention_weights = []
        for encoder_block in self.encoder_blocks:
            x, attn_weights = encoder_block(x, training=training)
            attention_weights.append(attn_weights)
        
        if return_attention:
            return x, attention_weights
        return x
    
    def get_attention_weights(self, x):
        """Get attention weights for interpretability."""
        _, attention_weights = self.call(x, return_attention=True)
        return attention_weights
    
    def anomaly_score_from_attention(self, x):
        """
        Compute anomaly score based on attention weights.
        
        High anomaly scores indicate unusual attention patterns.
        """
        outputs, attention_weights = self.call(x, return_attention=True)
        
        # Compute entropy of attention distribution
        # High entropy = uniform attention (normal)
        # Low entropy = concentrated attention (potential anomaly)
        
        anomaly_scores = []
        for attn in attention_weights:
            # attn shape: (batch_size, n_heads, seq_len, seq_len)
            # Average over heads and compute attention entropy
            avg_attn = tf.reduce_mean(attn, axis=1)  # (batch_size, seq_len, seq_len)
            
            # Compute entropy for each position
            entropy = -tf.reduce_sum(avg_attn * tf.math.log(avg_attn + 1e-10), axis=-1)
            max_entropy = tf.math.log(tf.cast(tf.shape(avg_attn)[-1], tf.float32))
            normalized_entropy = entropy / max_entropy
            
            # Anomaly score is inverse of entropy (concentration of attention)
            score = 1.0 - tf.reduce_mean(normalized_entropy, axis=1)
            anomaly_scores.append(score)
        
        # Combine scores from all layers
        combined_score = tf.reduce_mean(tf.stack(anomaly_scores, axis=0), axis=0)
        return combined_score.numpy()
    
    def get_config(self):
        """Get model configuration."""
        return {
            'input_dim': self.input_dim,
            'd_model': self.d_model,
            'n_heads': self.n_heads,
            'n_layers': self.n_layers,
            'd_ff': self.d_ff
        }
    
    @classmethod
    def from_config(cls, config):
        """Create model from configuration."""
        return cls(**config)
