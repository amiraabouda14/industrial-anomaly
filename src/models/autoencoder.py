"""
Autoencoder model for unsupervised anomaly detection.
Learns to reconstruct normal sensor patterns and identifies deviations.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np


class Autoencoder(Model):
    """
    Autoencoder for time-series anomaly detection.
    
    Architecture:
    - Encoder: Compresses input to latent representation
    - Decoder: Reconstructs original input from latent space
    
    Anomaly Detection Strategy:
    - Train on normal data only
    - Compute reconstruction error on test data
    - High reconstruction error indicates anomaly
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: list = None,
        activation: str = 'relu',
        name: str = 'autoencoder'
    ):
        """
        Initialize Autoencoder.
        
        Args:
            input_dim: Dimension of input (flattened sequence)
            latent_dim: Dimension of latent space
            hidden_dims: List of hidden layer dimensions
            activation: Activation function name
            name: Model name
        """
        super().__init__(name=name)
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims or [64, 32]
        self.activation = activation
        
        # Build encoder
        self.encoder = self._build_encoder()
        
        # Build decoder
        self.decoder = self._build_decoder()
    
    def _build_encoder(self) -> Model:
        """Build encoder part of autoencoder."""
        inputs = keras.Input(shape=(self.input_dim,))
        x = inputs
        
        # Encoder layers
        for hidden_dim in self.hidden_dims:
            x = layers.Dense(hidden_dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.1)(x)
        
        # Latent space
        latent = layers.Dense(self.latent_dim, activation='linear', name='latent')(x)
        
        return Model(inputs, latent, name='encoder')
    
    def _build_decoder(self) -> Model:
        """Build decoder part of autoencoder."""
        latent_inputs = keras.Input(shape=(self.latent_dim,))
        x = latent_inputs
        
        # Reverse the hidden dimensions for decoder
        decoder_dims = list(reversed(self.hidden_dims))
        
        # Decoder layers
        for hidden_dim in decoder_dims:
            x = layers.Dense(hidden_dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.1)(x)
        
        # Output layer (reconstruct original input)
        outputs = layers.Dense(self.input_dim, activation='linear')(x)
        
        return Model(latent_inputs, outputs, name='decoder')
    
    def call(self, x):
        """Forward pass through autoencoder."""
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed
    
    def encode(self, x):
        """Encode input to latent representation."""
        return self.encoder(x)
    
    def decode(self, z):
        """Decode latent representation to reconstruction."""
        return self.decoder(z)
    
    def reconstruction_error(self, x):
        """
        Compute reconstruction error (MSE).
        
        Args:
            x: Input data
            
        Returns:
            Reconstruction error for each sample
        """
        reconstructed = self(x)
        error = tf.reduce_mean(tf.square(x - reconstructed), axis=1)
        return error.numpy()
    
    def get_config(self):
        """Get model configuration for saving."""
        return {
            'input_dim': self.input_dim,
            'latent_dim': self.latent_dim,
            'hidden_dims': self.hidden_dims,
            'activation': self.activation
        }
    
    @classmethod
    def from_config(cls, config):
        """Create model from configuration."""
        return cls(**config)


class VariationalAutoencoder(Model):
    """
    Variational Autoencoder (VAE) for probabilistic anomaly detection.
    
    Adds probabilistic modeling to standard autoencoder:
    - Encodes to mean and log-variance of latent distribution
    - Samples from latent space during training
    - Computes ELBO (Evidence Lower Bound) loss
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: list = None,
        activation: str = 'relu',
        name: str = 'vae'
    ):
        """Initialize Variational Autoencoder."""
        super().__init__(name=name)
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims or [64, 32]
        self.activation = activation
        
        # Build encoder that outputs mean and log-variance
        self.encoder = self._build_encoder()
        self.decoder = self._build_decoder()
    
    def _build_encoder(self) -> Model:
        """Build encoder with mean and log-variance outputs."""
        inputs = keras.Input(shape=(self.input_dim,))
        x = inputs
        
        for hidden_dim in self.hidden_dims:
            x = layers.Dense(hidden_dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
        
        # Mean and log-variance
        mean = layers.Dense(self.latent_dim, name='mean')(x)
        log_var = layers.Dense(self.latent_dim, name='log_var')(x)
        
        return Model(inputs, [mean, log_var], name='encoder')
    
    def _build_decoder(self) -> Model:
        """Build decoder."""
        latent_inputs = keras.Input(shape=(self.latent_dim,))
        x = latent_inputs
        
        for hidden_dim in reversed(self.hidden_dims):
            x = layers.Dense(hidden_dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
        
        outputs = layers.Dense(self.input_dim, activation='linear')(x)
        return Model(latent_inputs, outputs, name='decoder')
    
    def reparameterize(self, mean, log_var):
        """Reparameterization trick for sampling from latent space."""
        batch_size = tf.shape(mean)[0]
        epsilon = tf.random.normal(shape=(batch_size, self.latent_dim))
        z = mean + tf.exp(0.5 * log_var) * epsilon
        return z
    
    def call(self, x):
        """Forward pass through VAE."""
        mean, log_var = self.encoder(x)
        z = self.reparameterize(mean, log_var)
        reconstructed = self.decoder(z)
        return reconstructed, mean, log_var
    
    def reconstruction_error(self, x):
        """Compute anomaly score based on ELBO."""
        reconstructed, mean, log_var = self(x)
        
        # Reconstruction loss
        recon_loss = tf.reduce_mean(tf.square(x - reconstructed), axis=1)
        
        # KL divergence
        kl_loss = -0.5 * tf.reduce_mean(
            1 + log_var - tf.square(mean) - tf.exp(log_var),
            axis=1
        )
        
        # Combined ELBO-based anomaly score
        anomaly_score = recon_loss + 0.1 * kl_loss
        return anomaly_score.numpy()
