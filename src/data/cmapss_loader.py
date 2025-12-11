"""
Data loader for NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset.
Turbofan engine degradation simulation dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional


class CMAPSSLoader:
    """
    Loader for NASA CMAPSS dataset.
    
    Dataset characteristics:
    - 4 sub-datasets (FD001, FD002, FD003, FD004)
    - Each contains run-to-failure data for turbofan engines
    - 21 sensor measurements per time step
    - ~100-350 engines per dataset
    - ~120-360 cycles per engine (time steps)
    """
    
    # Column names for CMAPSS dataset
    SENSOR_COLS = [
        'T2', 'T24', 'T30', 'T50', 'P2', 'P15', 'P30', 'Nf', 'Nc',
        'epr', 'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed',
        'Nf_dmd', 'PCNfR_dmd', 'W31', 'W32'
    ]
    
    UNIT_ID_COL = 'unit_id'
    CYCLE_COL = 'cycle'
    RUL_COL = 'RUL'
    
    def __init__(self, data_path: str = 'data/raw/cmapss/'):
        """
        Initialize CMAPSS loader.
        
        Args:
            data_path: Path to CMAPSS data directory
        """
        self.data_path = Path(data_path)
        self.datasets = {}
        self.preprocessed = {}
    
    def load_dataset(self, dataset_name: str = 'FD001') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load a specific CMAPSS sub-dataset.
        
        Args:
            dataset_name: One of 'FD001', 'FD002', 'FD003', 'FD004'
            
        Returns:
            train_data: Training data
            test_data: Test data
        """
        train_file = self.data_path / f'{dataset_name}_train.txt'
        test_file = self.data_path / f'{dataset_name}_test.txt'
        rul_file = self.data_path / f'{dataset_name}_RUL.txt'
        
        # Read data with space delimiter
        train_data = pd.read_csv(
            train_file,
            sep=r'\s+',
            header=None,
            names=[self.UNIT_ID_COL, self.CYCLE_COL] + [f's_{i+1}' for i in range(21)]
        )
        
        test_data = pd.read_csv(
            test_file,
            sep=r'\s+',
            header=None,
            names=[self.UNIT_ID_COL, self.CYCLE_COL] + [f's_{i+1}' for i in range(21)]
        )
        
        # Read RUL values
        rul_values = pd.read_csv(rul_file, header=None, names=[self.RUL_COL])
        
        # Add RUL to training data
        train_data[self.RUL_COL] = train_data.groupby(self.UNIT_ID_COL)[self.CYCLE_COL].transform(
            lambda x: np.arange(len(x), 0, -1)
        )
        
        # Add RUL to test data
        test_data[self.RUL_COL] = test_data.groupby(self.UNIT_ID_COL)[self.CYCLE_COL].transform(
            lambda x: np.arange(len(x), 0, -1)
        )
        
        # Adjust test RUL based on provided values
        for idx, rul in enumerate(rul_values.values.flatten(), 1):
            test_data.loc[test_data[self.UNIT_ID_COL] == idx, self.RUL_COL] += (rul - 1)
        
        self.datasets[dataset_name] = (train_data, test_data)
        return train_data, test_data
    
    def create_sequences(
        self,
        data: pd.DataFrame,
        sequence_length: int = 30,
        stride: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding window sequences from time-series data.
        
        Args:
            data: Input dataframe with sensor columns
            sequence_length: Length of each sequence
            stride: Sliding window stride
            
        Returns:
            sequences: Array of sequences (n_samples, sequence_length, n_sensors)
            labels: Array of labels (RUL or anomaly status)
        """
        sequences = []
        labels = []
        
        for unit_id in data[self.UNIT_ID_COL].unique():
            unit_data = data[data[self.UNIT_ID_COL] == unit_id]
            sensor_data = unit_data[[f's_{i+1}' for i in range(21)]].values
            rul = unit_data[[self.RUL_COL]].values.flatten()
            
            # Create windows
            for i in range(0, len(sensor_data) - sequence_length, stride):
                sequences.append(sensor_data[i:i+sequence_length])
                # Use RUL at the end of sequence as label
                labels.append(rul[i+sequence_length-1])
        
        return np.array(sequences), np.array(labels)
    
    def prepare_train_test(
        self,
        dataset_name: str = 'FD001',
        sequence_length: int = 30,
        normalize: bool = True,
        rul_threshold: int = 30
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare training and test data with sequences.
        
        Args:
            dataset_name: CMAPSS sub-dataset name
            sequence_length: Sequence window length
            normalize: Whether to normalize data
            rul_threshold: RUL threshold to classify as anomaly (RUL < threshold)
            
        Returns:
            X_train, y_train, X_test, y_test: Training and test data/labels
        """
        # Load dataset
        train_data, test_data = self.load_dataset(dataset_name)
        
        # Create sequences
        X_train, y_train_rul = self.create_sequences(train_data, sequence_length)
        X_test, y_test_rul = self.create_sequences(test_data, sequence_length)
        
        # Normalize if requested
        if normalize:
            # Compute normalization on training data
            mean = X_train.reshape(-1, 21).mean(axis=0)
            std = X_train.reshape(-1, 21).std(axis=0)
            
            X_train = (X_train - mean) / (std + 1e-10)
            X_test = (X_test - mean) / (std + 1e-10)
            
            self.preprocessed[dataset_name] = {'mean': mean, 'std': std}
        
        # Convert RUL to binary labels (normal/anomaly)
        y_train = (y_train_rul < rul_threshold).astype(int)
        y_test = (y_test_rul < rul_threshold).astype(int)
        
        return X_train, y_train, X_test, y_test
    
    def get_normal_data(
        self,
        dataset_name: str = 'FD001',
        sequence_length: int = 30,
        normalize: bool = True,
        rul_threshold: int = 30
    ) -> np.ndarray:
        """
        Get only normal (non-anomalous) training data for unsupervised anomaly detection.
        
        Args:
            dataset_name: CMAPSS sub-dataset name
            sequence_length: Sequence window length
            normalize: Whether to normalize data
            rul_threshold: RUL threshold for normal data
            
        Returns:
            X_normal: Normal sequences only
        """
        train_data, _ = self.load_dataset(dataset_name)
        X_train, y_train_rul = self.create_sequences(train_data, sequence_length)
        
        # Select only normal samples
        mask = y_train_rul >= rul_threshold
        X_normal = X_train[mask]
        
        if normalize:
            mean = X_normal.reshape(-1, 21).mean(axis=0)
            std = X_normal.reshape(-1, 21).std(axis=0)
            X_normal = (X_normal - mean) / (std + 1e-10)
            self.preprocessed[dataset_name] = {'mean': mean, 'std': std}
        
        return X_normal


class CMAPSSAnomalyLabeler:
    """
    Utility for creating anomaly labels for CMAPSS data.
    Different labeling strategies available.
    """
    
    @staticmethod
    def rul_based(rul_values: np.ndarray, threshold: int = 30) -> np.ndarray:
        """
        Label based on RUL threshold.
        
        Args:
            rul_values: Remaining useful life values
            threshold: RUL threshold (samples with RUL < threshold are anomalies)
            
        Returns:
            Binary labels (0=normal, 1=anomaly)
        """
        return (rul_values < threshold).astype(int)
    
    @staticmethod
    def degradation_based(rul_values: np.ndarray, severity_threshold: float = 0.3) -> np.ndarray:
        """
        Label based on degradation severity.
        
        Args:
            rul_values: Remaining useful life values
            severity_threshold: Fraction of lifecycle where engine is degraded
            
        Returns:
            Binary labels
        """
        max_rul = rul_values.max()
        degraded_threshold = max_rul * (1 - severity_threshold)
        return (rul_values < degraded_threshold).astype(int)
    
    @staticmethod
    def progressive_labeling(rul_values: np.ndarray, num_classes: int = 3) -> np.ndarray:
        """
        Create progressive labels (early warning system).
        
        Args:
            rul_values: Remaining useful life values
            num_classes: Number of warning levels
            
        Returns:
            Multi-class labels (0=healthy, 1=warning, 2=critical)
        """
        max_rul = rul_values.max()
        labels = np.zeros_like(rul_values)
        
        # Critical zone
        labels[rul_values < max_rul * 0.2] = 2
        
        # Warning zone
        labels[(rul_values >= max_rul * 0.2) & (rul_values < max_rul * 0.5)] = 1
        
        return labels
