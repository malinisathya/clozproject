"""
Textual Feature Extraction Module
Uses BERT/RoBERTa for NLP embeddings to capture semantic information
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Union
from pathlib import Path
import logging
from transformers import (
    BertTokenizer, 
    BertModel, 
    RobertaTokenizer, 
    RobertaModel,
    AutoTokenizer,
    AutoModel
)
import numpy as np
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextEncoder(nn.Module):
    """Base class for text encoders"""
    
    def __init__(self, model_name: str, device: str = 'cuda'):
        """Initialize the text encoder
        
        Args:
            model_name: Name of the pre-trained model
            device: Device to run the model on
        """
        super().__init__()
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        
    def load_pretrained(self):
        """Load pre-trained model and tokenizer"""
        raise NotImplementedError
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts to embeddings
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of text embeddings
        """
        raise NotImplementedError
        
    def forward(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Forward pass through the encoder"""
        return self.encode(texts, max_length)


class BertEncoder(TextEncoder):
    """BERT-based text encoder"""
    
    def __init__(self, model_name: str = 'bert-base-uncased', device: str = 'cuda'):
        super().__init__(model_name, device)
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load BERT model and tokenizer"""
        logger.info(f"Loading BERT model: {self.model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("BERT model loaded successfully")
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts using BERT
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of shape (batch_size, embedding_dim)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
            
        return embeddings


class RobertaEncoder(TextEncoder):
    """RoBERTa-based text encoder"""
    
    def __init__(self, model_name: str = 'roberta-base', device: str = 'cuda'):
        super().__init__(model_name, device)
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load RoBERTa model and tokenizer"""
        logger.info(f"Loading RoBERTa model: {self.model_name}")
        self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
        self.model = RobertaModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("RoBERTa model loaded successfully")
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts using RoBERTa
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of shape (batch_size, embedding_dim)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
            
        return embeddings


class TextFeatureExtractor:
    """High-level interface for text feature extraction"""
    
    ENCODERS = {
        'bert': BertEncoder,
        'roberta': RobertaEncoder,
    }
    
    def __init__(self, 
                 encoder_type: str = 'bert',
                 model_name: Optional[str] = None,
                 device: str = 'cuda',
                 cache_dir: Optional[str] = None):
        """Initialize the text feature extractor
        
        Args:
            encoder_type: Type of encoder ('bert', 'roberta')
            model_name: Specific model name (overrides encoder_type)
            device: Device to run on
            cache_dir: Directory to cache models
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        if model_name:
            # Use custom model
            logger.info(f"Loading custom model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
            self.model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
            self.model.to(self.device)
            self.model.eval()
            self.embedding_dim = self.model.config.hidden_size
        else:
            # Use predefined encoder
            if encoder_type not in self.ENCODERS:
                raise ValueError(f"Unknown encoder type: {encoder_type}. "
                               f"Available: {list(self.ENCODERS.keys())}")
            
            encoder_class = self.ENCODERS[encoder_type]
            model = model_name or 'bert-base-uncased' if encoder_type == 'bert' else 'roberta-base'
            encoder = encoder_class(model, device=str(self.device))
            self.tokenizer = encoder.tokenizer
            self.model = encoder.model
            self.embedding_dim = self.model.config.hidden_size
            
        logger.info(f"Text Feature Extractor initialized. Embedding dim: {self.embedding_dim}")
        
    def extract_features(self, 
                         texts: List[str], 
                         max_length: int = 256,
                         batch_size: int = 32,
                         show_progress: bool = True) -> np.ndarray:
        """Extract features from a list of texts
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of features
        """
        all_features = []
        
        # Process in batches
        num_batches = (len(texts) + batch_size - 1) // batch_size
        iterator = range(0, len(texts), batch_size)
        
        if show_progress:
            iterator = tqdm(iterator, total=num_batches, desc="Extracting text features")
            
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                # Use [CLS] token embedding
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
            all_features.append(features)
            
        return np.vstack(all_features)
    
    def extract_single(self, text: str, max_length: int = 256) -> np.ndarray:
        """Extract features from a single text
        
        Args:
            text: Text string
            max_length: Maximum sequence length
            
        Returns:
            NumPy array of features
        """
        features = self.extract_features([text], max_length, batch_size=1, show_progress=False)
        return features[0]
    
    def save(self, path: Union[str, Path]):
        """Save the model weights
        
        Args:
            path: Path to save the model
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")
        
    def load(self, path: Union[str, Path]):
        """Load model weights
        
        Args:
            path: Path to load the model from
        """
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        logger.info(f"Model loaded from {path}")


def get_text_encoder(encoder_type: str = 'bert', 
                     model_name: Optional[str] = None,
                     device: str = 'cuda') -> TextFeatureExtractor:
    """Factory function to get a text encoder
    
    Args:
        encoder_type: Type of encoder ('bert', 'roberta')
        model_name: Specific model name
        device: Device to run on
        
    Returns:
        TextFeatureExtractor instance
    """
    return TextFeatureExtractor(encoder_type=encoder_type, 
                                model_name=model_name, 
                                device=device)


if __name__ == "__main__":
    # Example usage
    import sys
    sys.path.append('..')
    from config import ModelConfig
    
    # Initialize encoder
    encoder = get_text_encoder(encoder_type='bert', device='cpu')
    
    # Test with sample texts
    sample_texts = [
        "This is a real news article about current events.",
        "BREAKING: Fake news story with misleading information!"
    ]
    
    features = encoder.extract_features(sample_texts, batch_size=2)
    print(f"Extracted features shape: {features.shape}")
    print(f"Sample feature vector (first text): {features[0][:10]}...")
