"""
Data Acquisition Module for Multimodal Fake News Detection
Supports Fakeddit, GossipCop, and PolitiFact datasets
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import pandas as pd
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Handles downloading and extraction of multimodal fake news datasets"""
    
    # Dataset URLs (These are example URLs - replace with actual dataset URLs)
    DATASET_URLS = {
        'gossipcop': {
            'url': 'https://www.dropbox.com/s/a0w9jua8s7h0ek6/gossipcop.zip?dl=1',
            'description': 'GossipCop fake news dataset with text and images'
        },
        'fakeddit': {
            'url': 'https://github.com/nguynthuy/dataset/releases/download/v1.0/fakeddit.zip',
            'description': 'Fakeddit multimodal fake news dataset'
        },
        'politifact': {
            'url': 'https://www.dropbox.com/s/1234567890/politifact.zip?dl=1',
            'description': 'PolitiFact fake news dataset'
        }
    }
    
    def __init__(self, data_dir: str):
        """Initialize the dataset downloader
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_dataset(self, dataset_name: str, force: bool = False) -> Path:
        """Download a dataset by name
        
        Args:
            dataset_name: Name of the dataset ('gossipcop', 'fakeddit', 'politifact')
            force: Whether to force re-download if already exists
            
        Returns:
            Path to the downloaded dataset directory
        """
        if dataset_name not in self.DATASET_URLS:
            raise ValueError(f"Unknown dataset: {dataset_name}. "
                           f"Available: {list(self.DATASET_URLS.keys())}")
        
        dataset_path = self.data_dir / dataset_name
        
        # Check if already downloaded
        if dataset_path.exists() and not force:
            logger.info(f"Dataset {dataset_name} already exists at {dataset_path}")
            return dataset_path
        
        url = self.DATASET_URLS[dataset_name]['url']
        logger.info(f"Downloading {dataset_name} from {url}")
        
        # Download the file
        zip_path = self.data_dir / f"{dataset_name}.zip"
        self._download_file(url, zip_path)
        
        # Extract the archive
        logger.info(f"Extracting {dataset_name}...")
        self._extract_archive(zip_path, self.data_dir)
        
        # Clean up zip file
        zip_path.unlink()
        
        logger.info(f"Dataset {dataset_name} downloaded and extracted successfully!")
        return dataset_path
    
    def _download_file(self, url: str, dest_path: Path, chunk_size: int = 8192):
        """Download a file from URL with progress bar
        
        Args:
            url: URL to download from
            dest_path: Destination path for the downloaded file
            chunk_size: Size of chunks to download
        """
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest_path, 'wb') as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    def _extract_archive(self, archive_path: Path, extract_to: Path):
        """Extract zip or tar archive
        
        Args:
            archive_path: Path to the archive file
            extract_to: Directory to extract to
        """
        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.suffix in ['.tar', '.gz', '.bz2']:
            with tarfile.open(archive_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
        else:
            raise ValueError(f"Unsupported archive format: {archive_path.suffix}")
    
    def list_available_datasets(self) -> Dict:
        """List all available datasets
        
        Returns:
            Dictionary of available datasets with their descriptions
        """
        return {name: info['description'] for name, info in self.DATASET_URLS.items()}


class DataPreprocessor:
    """Handles preprocessing of text and image data"""
    
    def __init__(self, max_text_length: int = 256, image_size: Tuple[int, int] = (224, 224)):
        """Initialize the preprocessor
        
        Args:
            max_text_length: Maximum length of text sequences
            image_size: Target size for images (height, width)
        """
        self.max_text_length = max_text_length
        self.image_size = image_size
        
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text data
        
        Args:
            text: Raw text string
            
        Returns:
            Preprocessed text string
        """
        if not isinstance(text, str):
            text = str(text)
            
        # Basic text cleaning
        text = text.strip()
        text = ' '.join(text.split())  # Normalize whitespace
        
        # Truncate to max length
        if len(text) > self.max_text_length:
            text = text[:self.max_text_length]
            
        return text
    
    def preprocess_dataset(self, data_path: Path, dataset_type: str = 'csv') -> pd.DataFrame:
        """Load and preprocess the entire dataset
        
        Args:
            data_path: Path to the dataset
            dataset_type: Type of dataset file ('csv', 'json')
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info(f"Loading dataset from {data_path}")
        
        if dataset_type == 'csv':
            df = pd.read_csv(data_path)
        elif dataset_type == 'json':
            df = pd.read_json(data_path)
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")
        
        # Preprocess text column
        if 'text' in df.columns:
            df['text'] = df['text'].apply(self.preprocess_text)
        elif 'statement' in df.columns:
            df['text'] = df['statement'].apply(self.preprocess_text)
            df = df.rename(columns={'statement': 'text'})
            
        # Preprocess label column
        if 'label' not in df.columns:
            if 'fake' in df.columns:
                df['label'] = df['fake'].astype(int)
            elif 'is_fake' in df.columns:
                df['label'] = df['is_fake'].astype(int)
                
        logger.info(f"Dataset loaded: {len(df)} samples")
        return df
    
    def create_splits(self, df: pd.DataFrame, 
                     train_ratio: float = 0.7, 
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15,
                     seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train, validation, and test sets
        
        Args:
            df: Input DataFrame
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data
            test_ratio: Ratio of test data
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        from sklearn.model_selection import train_test_split
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df, 
            test_size=(val_ratio + test_ratio), 
            random_state=seed,
            stratify=df['label']
        )
        
        # Second split: val vs test
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=seed,
            stratify=temp_df['label']
        )
        
        logger.info(f"Data splits created: Train={len(train_df)}, "
                   f"Val={len(val_df)}, Test={len(test_df)}")
        
        return train_df, val_df, test_df
    
    def save_splits(self, train_df: pd.DataFrame, 
                   val_df: pd.DataFrame, 
                   test_df: pd.DataFrame,
                   output_dir: Path):
        """Save dataset splits to disk
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            output_dir: Directory to save splits
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(output_dir / 'train.csv', index=False)
        val_df.to_csv(output_dir / 'val.csv', index=False)
        test_df.to_csv(output_dir / 'test.csv', index=False)
        
        logger.info(f"Dataset splits saved to {output_dir}")


def prepare_sample_data(output_dir: str):
    """Create sample data for testing when real data is not available
    
    Args:
        output_dir: Directory to save sample data
    """
    import numpy as np
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample dataset
    np.random.seed(42)
    num_samples = 1000
    
    sample_data = {
        'id': list(range(num_samples)),
        'text': [
            f"Sample news statement {i}: " + 
            "This is a sample news article about current events. " * 5
            for i in range(num_samples)
        ],
        'label': np.random.randint(0, 2, num_samples).tolist(),
        'image_path': [f"images/img_{i}.jpg" for i in range(num_samples)]
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv(output_dir / 'sample_dataset.csv', index=False)
    
    # Create train/val/test splits
    train_df, val_df, test_df = DataPreprocessor().create_splits(df)
    DataPreprocessor().save_splits(train_df, val_df, test_df, output_dir / 'splits')
    
    logger.info(f"Sample data created at {output_dir}")
    return output_dir / 'splits'


if __name__ == "__main__":
    # Example usage
    from config import DATA_DIR
    
    # Create sample data for testing
    prepare_sample_data(DATA_DIR)
    
    print("Data preparation complete!")
