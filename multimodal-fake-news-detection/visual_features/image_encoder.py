"""
Visual Feature Extraction Module
Uses CNN (ResNet-50/ViT) for image feature extraction to detect manipulations
"""

import sys
import torch
import torch.nn as nn
from typing import Optional, List, Union, Tuple
from pathlib import Path
import logging
import numpy as np
from PIL import Image
from tqdm import tqdm

# Try to import torchvision
try:
    import torchvision.models as models
    import torchvision.transforms as transforms
except ImportError:
    print("torchvision not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "torchvision"])
    import torchvision.models as models
    import torchvision.transforms as transforms

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageEncoder(nn.Module):
    """Base class for image encoders"""
    
    def __init__(self, model_name: str, device: str = 'cuda'):
        """Initialize the image encoder
        
        Args:
            model_name: Name of the pre-trained model
            device: Device to run the model on
        """
        super().__init__()
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = None
        
    def load_pretrained(self):
        """Load pre-trained model"""
        raise NotImplementedError
        
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a single image
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed tensor
        """
        return self.transform(image)
        
    def encode(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode images to feature vectors
        
        Args:
            images: List of PIL Images
            
        Returns:
            Tensor of image features
        """
        raise NotImplementedError
        
    def forward(self, images: List[Image.Image]) -> torch.Tensor:
        """Forward pass through the encoder"""
        return self.encode(images)


class ResNet50Encoder(ImageEncoder):
    """ResNet-50 based image encoder"""
    
    def __init__(self, pretrained: bool = True, device: str = 'cuda'):
        super().__init__('resnet50', device)
        self.pretrained = pretrained
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load pre-trained ResNet-50 model"""
        logger.info(f"Loading ResNet-50 model (pretrained={self.pretrained})")
        
        # Load ResNet-50 model
        self.model = models.resnet50(pretrained=self.pretrained)
        
        # Remove the final classification layer to get features
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.to(self.device)
        self.model.eval()
        
        # Define image transformations
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info("ResNet-50 model loaded successfully")
        
    def encode(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode images using ResNet-50
        
        Args:
            images: List of PIL Images
            
        Returns:
            Tensor of shape (batch_size, 2048)
        """
        # Preprocess images
        tensors = [self.preprocess_image(img) for img in images]
        batch = torch.stack(tensors).to(self.device)
        
        # Get features
        with torch.no_grad():
            features = self.model(batch)
            features = features.squeeze(-1).squeeze(-1)  # Remove spatial dimensions
            
        return features


class ViTEncoder(ImageEncoder):
    """Vision Transformer (ViT) based image encoder"""
    
    def __init__(self, model_name: str = 'vit-base-patch16-224', 
                 pretrained: bool = True, device: str = 'cuda'):
        super().__init__(model_name, device)
        self.pretrained = pretrained
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load pre-trained ViT model"""
        logger.info(f"Loading ViT model: {self.model_name}")
        
        try:
            # Try to load from transformers
            from transformers import ViTForImageClassification, ViTImageProcessor
            
            self.processor = ViTImageProcessor.from_pretrained(self.model_name)
            self.model = ViTForImageClassification.from_pretrained(self.model_name)
            
            # Remove the classification head
            self.model = self.model.vit
            
            self.transform = None  # Will use processor instead
            
        except ImportError:
            # Fallback to torchvision if transformers not available
            logger.warning("transformers not available, using torchvision ViT")
            if 'vit_b_16' in self.model_name:
                self.model = models.vit_b_16(pretrained=self.pretrained)
            else:
                self.model = models.vit_b_32(pretrained=self.pretrained)
                
            # Define transformations
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("ViT model loaded successfully")
        
    def encode(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode images using ViT
        
        Args:
            images: List of PIL Images
            
        Returns:
            Tensor of image features
        """
        if hasattr(self, 'processor') and self.processor is not None:
            # Using transformers
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                features = outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        else:
            # Fallback to torchvision
            tensors = [self.transform(img) for img in images]
            batch = torch.stack(tensors).to(self.device)
            
            with torch.no_grad():
                features = self.model(batch)
                
        return features


class ImageFeatureExtractor:
    """High-level interface for image feature extraction"""
    
    ENCODERS = {
        'resnet50': ResNet50Encoder,
        'vit': ViTEncoder,
    }
    
    def __init__(self, 
                 encoder_type: str = 'resnet50',
                 model_name: Optional[str] = None,
                 device: str = 'cuda',
                 image_size: Tuple[int, int] = (224, 224)):
        """Initialize the image feature extractor
        
        Args:
            encoder_type: Type of encoder ('resnet50', 'vit')
            model_name: Specific model name (for ViT)
            device: Device to run on
            image_size: Target image size
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        
        # Get encoder class
        if encoder_type not in self.ENCODERS:
            raise ValueError(f"Unknown encoder type: {encoder_type}. "
                           f"Available: {list(self.ENCODERS.keys())}")
        
        encoder_class = self.ENCODERS[encoder_type]
        
        if encoder_type == 'vit':
            self.encoder = encoder_class(model_name or 'vit-base-patch16-224', 
                                         device=str(self.device))
        else:
            self.encoder = encoder_class(device=str(self.device))
        
        self.model = self.encoder.model
        self.transform = self.encoder.transform
        
        # Determine embedding dimension
        if encoder_type == 'resnet50':
            self.embedding_dim = 2048
        else:
            self.embedding_dim = 768  # ViT base
            
        logger.info(f"Image Feature Extractor initialized. Embedding dim: {self.embedding_dim}")
        
    def load_image(self, image_path: Union[str, Path]) -> Image.Image:
        """Load an image from path
        
        Args:
            image_path: Path to the image file
            
        Returns:
            PIL Image
        """
        try:
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            return Image.new('RGB', self.image_size, (128, 128, 128))
    
    def extract_features(self, 
                        image_paths: List[Union[str, Path]], 
                        batch_size: int = 32,
                        show_progress: bool = True) -> np.ndarray:
        """Extract features from a list of images
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of features
        """
        all_features = []
        
        # Process in batches
        num_batches = (len(image_paths) + batch_size - 1) // batch_size
        iterator = range(0, len(image_paths), batch_size)
        
        if show_progress:
            iterator = tqdm(iterator, total=num_batches, desc="Extracting image features")
            
        for i in iterator:
            batch_paths = image_paths[i:i + batch_size]
            
            # Load images
            images = [self.load_image(path) for path in batch_paths]
            
            # Get features
            features = self.encoder.encode(images).cpu().numpy()
            all_features.append(features)
            
        return np.vstack(all_features)
    
    def extract_single(self, image_path: Union[str, Path]) -> np.ndarray:
        """Extract features from a single image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            NumPy array of features
        """
        features = self.extract_features([image_path], batch_size=1, show_progress=False)
        return features[0]
    
    def extract_from_pil(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Extract features from PIL Images
        
        Args:
            images: List of PIL Images
            batch_size: Batch size for processing
            
        Returns:
            NumPy array of features
        """
        all_features = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            features = self.encoder.encode(batch).cpu().numpy()
            all_features.append(features)
            
        return np.vstack(all_features)
    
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


def get_image_encoder(encoder_type: str = 'resnet50',
                     model_name: Optional[str] = None,
                     device: str = 'cuda') -> ImageFeatureExtractor:
    """Factory function to get an image encoder
    
    Args:
        encoder_type: Type of encoder ('resnet50', 'vit')
        model_name: Specific model name
        device: Device to run on
        
    Returns:
        ImageFeatureExtractor instance
    """
    return ImageFeatureExtractor(encoder_type=encoder_type,
                                model_name=model_name,
                                device=device)


if __name__ == "__main__":
    # Example usage
    from config import ModelConfig
    
    # Initialize encoder
    encoder = get_image_encoder(encoder_type='resnet50', device='cpu')
    
    # Create a dummy image for testing
    test_image = Image.new('RGB', (512, 512), color='red')
    
    # Extract features
    features = encoder.extract_from_pil([test_image])
    print(f"Extracted features shape: {features.shape}")
    print(f"Sample feature vector: {features[0][:10]}...")
