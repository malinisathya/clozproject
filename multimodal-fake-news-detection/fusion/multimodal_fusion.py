"""
Multimodal Fusion Module
Combines text and image features using various fusion strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalFusion(nn.Module):
    """Base class for multimodal fusion strategies"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int):
        """Initialize multimodal fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
        """
        super().__init__()
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.output_dim = output_dim
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Forward pass for fusion
        
        Args:
            text_features: Text feature tensor (batch_size, text_dim)
            image_features: Image feature tensor (batch_size, image_dim)
            
        Returns:
            Fused features (batch_size, output_dim)
        """
        raise NotImplementedError


class ConcatenationFusion(MultimodalFusion):
    """Simple concatenation-based fusion"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int, dropout: float = 0.3):
        """Initialize concatenation fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
            dropout: Dropout rate
        """
        super().__init__(text_dim, image_dim, output_dim)
        
        # Calculate input dimension
        concat_dim = text_dim + image_dim
        
        # Projection layer
        self.projection = nn.Sequential(
            nn.Linear(concat_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Concatenate and project features
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Fused features
        """
        # Concatenate features
        concatenated = torch.cat([text_features, image_features], dim=1)
        
        # Project to output dimension
        output = self.projection(concatenated)
        
        return output


class AttentionFusion(MultimodalFusion):
    """Attention-based fusion for text and image features"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int, 
                 hidden_dim: int = 512, dropout: float = 0.3):
        """Initialize attention fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
            hidden_dim: Hidden dimension for attention
            dropout: Dropout rate
        """
        super().__init__(text_dim, image_dim, output_dim)
        
        # Project features to common dimension
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        
        # Attention layers
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Fuse features using attention
        
        Args:
            text_features: Text feature tensor (batch_size, text_dim)
            image_features: Image feature tensor (batch_size, image_dim)
            
        Returns:
            Fused features
        """
        # Project to common dimension
        text_proj = self.text_projection(text_features).unsqueeze(1)  # (batch, 1, hidden)
        image_proj = self.image_projection(image_features).unsqueeze(1)  # (batch, 1, hidden)
        
        # Combine as sequence
        combined = torch.cat([text_proj, image_proj], dim=1)  # (batch, 2, hidden)
        
        # Apply self-attention
        attended, _ = self.attention(combined, combined, combined)
        
        # Aggregate (mean pooling)
        aggregated = attended.mean(dim=1)  # (batch, hidden)
        
        # Project to output dimension
        output = self.output_projection(aggregated)
        
        return output


class EarlyFusion(MultimodalFusion):
    """Early fusion: combine raw features before processing"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int,
                 hidden_dims: List[int] = [512, 256], dropout: float = 0.3):
        """Initialize early fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
        """
        super().__init__(text_dim, image_dim, output_dim)
        
        # Concatenate and build MLP
        concat_dim = text_dim + image_dim
        layers = []
        prev_dim = concat_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
            
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Early fusion forward pass
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Fused features
        """
        # Concatenate features
        concatenated = torch.cat([text_features, image_features], dim=1)
        
        # Pass through MLP
        output = self.mlp(concatenated)
        
        return output


class LateFusion(MultimodalFusion):
    """Late fusion: process each modality separately, then combine"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int,
                 text_hidden_dim: int = 256, image_hidden_dim: int = 256,
                 dropout: float = 0.3):
        """Initialize late fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
            text_hidden_dim: Hidden dimension for text branch
            image_hidden_dim: Hidden dimension for image branch
            dropout: Dropout rate
        """
        super().__init__(text_dim, image_dim, output_dim)
        
        # Text branch
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, text_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Image branch
        self.image_branch = nn.Sequential(
            nn.Linear(image_dim, image_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion branch
        fusion_input_dim = text_hidden_dim + image_hidden_dim
        self.fusion_branch = nn.Sequential(
            nn.Linear(fusion_input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Late fusion forward pass
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Fused features
        """
        # Process each modality separately
        text_out = self.text_branch(text_features)
        image_out = self.image_branch(image_features)
        
        # Concatenate outputs
        concatenated = torch.cat([text_out, image_out], dim=1)
        
        # Fuse
        output = self.fusion_branch(concatenated)
        
        return output


class GatedFusion(MultimodalFusion):
    """Gated fusion: use gating mechanism to weight modalities"""
    
    def __init__(self, text_dim: int, image_dim: int, output_dim: int,
                 hidden_dim: int = 512, dropout: float = 0.3):
        """Initialize gated fusion
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            output_dim: Dimension of output features
            hidden_dim: Hidden dimension for gating
            dropout: Dropout rate
        """
        super().__init__(text_dim, image_dim, output_dim)
        
        # Project features
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Gated fusion forward pass
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Fused features
        """
        # Project features
        text_proj = self.text_projection(text_features)
        image_proj = self.image_projection(image_features)
        
        # Compute gating values
        gate_values = self.gate(torch.cat([text_proj, image_proj], dim=1))
        
        # Apply gating (weighted combination)
        fused = gate_values * text_proj + (1 - gate_values) * image_proj
        
        # Output projection
        output = self.output_projection(fused)
        
        return output


def get_fusion_module(fusion_type: str, 
                      text_dim: int, 
                      image_dim: int,
                      output_dim: int,
                      **kwargs) -> MultimodalFusion:
    """Factory function to get a fusion module
    
    Args:
        fusion_type: Type of fusion ('concatenate', 'attention', 'early', 'late', 'gated')
        text_dim: Dimension of text features
        image_dim: Dimension of image features
        output_dim: Dimension of output features
        **kwargs: Additional arguments for specific fusion types
        
    Returns:
        MultimodalFusion instance
    """
    fusion_types = {
        'concatenate': ConcatenationFusion,
        'attention': AttentionFusion,
        'early': EarlyFusion,
        'late': LateFusion,
        'gated': GatedFusion,
    }
    
    if fusion_type not in fusion_types:
        raise ValueError(f"Unknown fusion type: {fusion_type}. "
                        f"Available: {list(fusion_types.keys())}")
    
    fusion_class = fusion_types[fusion_type]
    return fusion_class(text_dim, image_dim, output_dim, **kwargs)


class MultimodalClassifier(nn.Module):
    """Complete multimodal classification model"""
    
    def __init__(self, 
                 text_dim: int,
                 image_dim: int,
                 num_classes: int = 2,
                 fusion_type: str = 'concatenate',
                 hidden_dims: List[int] = [512, 256],
                 dropout: float = 0.3):
        """Initialize multimodal classifier
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            num_classes: Number of output classes
            fusion_type: Type of fusion to use
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
        """
        super().__init__()
        
        # Fusion module
        fusion_output_dim = hidden_dims[0] if hidden_dims else 256
        self.fusion = get_fusion_module(
            fusion_type, text_dim, image_dim, fusion_output_dim, dropout=dropout
        )
        
        # Classification head
        layers = []
        prev_dim = fusion_output_dim
        
        for hidden_dim in hidden_dims[1:]:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
            
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Forward pass
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Class logits
        """
        # Fuse features
        fused = self.fusion(text_features, image_features)
        
        # Classify
        logits = self.classifier(fused)
        
        return logits
    
    def predict(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Get predictions
        
        Args:
            text_features: Text feature tensor
            image_features: Image feature tensor
            
        Returns:
            Predicted class indices
        """
        logits = self.forward(text_features, image_features)
        predictions = torch.argmax(logits, dim=1)
        
        return predictions


if __name__ == "__main__":
    # Test the fusion modules
    batch_size = 4
    text_dim = 768  # BERT
    image_dim = 2048  # ResNet-50
    output_dim = 256
    
    # Create sample data
    text_features = torch.randn(batch_size, text_dim)
    image_features = torch.randn(batch_size, image_dim)
    
    # Test each fusion type
    fusion_types = ['concatenate', 'attention', 'early', 'late', 'gated']
    
    for fusion_type in fusion_types:
        fusion = get_fusion_module(fusion_type, text_dim, image_dim, output_dim)
        output = fusion(text_features, image_features)
        print(f"{fusion_type}: {output.shape}")
    
    # Test complete classifier
    classifier = MultimodalClassifier(text_dim, image_dim, num_classes=2)
    logits = classifier(text_features, image_features)
    print(f"\nClassifier output: {logits.shape}")
