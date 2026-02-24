"""
Classification & Training Module
DNN/LSTM classifier with training and evaluation functions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Dict, List, Tuple, Any
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalDataset(Dataset):
    """Dataset for multimodal fake news detection"""
    
    def __init__(self, 
                 text_features: np.ndarray, 
                 image_features: np.ndarray, 
                 labels: Optional[np.ndarray] = None):
        """Initialize the dataset
        
        Args:
            text_features: Text feature array (N, text_dim)
            image_features: Image feature array (N, image_dim)
            labels: Label array (N,) or None for test data
        """
        self.text_features = torch.FloatTensor(text_features)
        self.image_features = torch.FloatTensor(image_features)
        self.labels = torch.LongTensor(labels) if labels is not None else None
        
    def __len__(self) -> int:
        return len(self.text_features)
    
    def __getitem__(self, idx: int) -> Tuple:
        if self.labels is not None:
            return self.text_features[idx], self.image_features[idx], self.labels[idx]
        return self.text_features[idx], self.image_features[idx]


class MultimodalLSTMClassifier(nn.Module):
    """LSTM-based classifier for multimodal features"""
    
    def __init__(self, 
                 text_dim: int, 
                 image_dim: int, 
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 num_classes: int = 2,
                 dropout: float = 0.3):
        """Initialize LSTM classifier
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        
        # Combine features
        self.feature_dim = text_dim + image_dim
        
        # LSTM for sequential processing
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """Forward pass
        
        Args:
            text_features: Text features (batch_size, text_dim)
            image_features: Image features (batch_size, image_dim)
            
        Returns:
            Class logits
        """
        # Concatenate features
        combined = torch.cat([text_features, image_features], dim=1)
        
        # Add sequence dimension for LSTM
        combined = combined.unsqueeze(1)  # (batch, seq_len=1, features)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(combined)
        
        # Use last hidden state
        features = hidden[-1]  # (batch, hidden_dim)
        
        # Classify
        logits = self.classifier(features)
        
        return logits


class MultimodalDNNClassifier(nn.Module):
    """DNN-based classifier for multimodal features"""
    
    def __init__(self, 
                 text_dim: int, 
                 image_dim: int, 
                 hidden_dims: List[int] = [512, 256, 128],
                 num_classes: int = 2,
                 dropout: float = 0.3):
        """Initialize DNN classifier
        
        Args:
            text_dim: Dimension of text features
            image_dim: Dimension of image features
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        
        # Combine features
        input_dim = text_dim + image_dim
        
        # Build MLP
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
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
            text_features: Text features (batch_size, text_dim)
            image_features: Image features (batch_size, image_dim)
            
        Returns:
            Class logits
        """
        # Concatenate features
        combined = torch.cat([text_features, image_features], dim=1)
        
        # Classify
        logits = self.classifier(combined)
        
        return logits


class Trainer:
    """Trainer class for model training and evaluation"""
    
    def __init__(self, 
                 model: nn.Module,
                 device: str = 'cuda',
                 learning_rate: float = 2e-5,
                 weight_decay: float = 0.01,
                 class_weights: Optional[torch.Tensor] = None,
                 loss_type: str = 'cross_entropy'):
        """Initialize trainer
        
        Args:
            model: PyTorch model
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for optimizer
            class_weights: Weights for class balancing
            loss_type: Loss type ('cross_entropy' or 'bce')
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.loss_type = loss_type
        
        # Loss and optimizer
        if loss_type == 'bce':
            # Binary Cross-Entropy with Logits for binary classification
            self.criterion = nn.BCEWithLogitsLoss(weight=class_weights)
        else:
            # Cross-Entropy for multi-class classification
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2, verbose=True
        )
        
        # Training history - expanded to include all splits
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'test_loss': [],
            'train_acc': [],
            'val_acc': [],
            'test_acc': [],
            'train_f1': [],
            'val_f1': [],
            'test_f1': [],
            'train_roc_auc': [],
            'val_roc_auc': [],
            'test_roc_auc': []
        }
        
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch
        
        Args:
            dataloader: Training data loader
            
        Returns:
            Dictionary of metrics
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        for batch in tqdm(dataloader, desc="Training"):
            text_features = batch[0].to(self.device)
            image_features = batch[1].to(self.device)
            labels = batch[2].to(self.device)
            
            # Convert labels to float for BCE loss
            if self.loss_type == 'bce':
                labels = labels.float()
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(text_features, image_features)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels.long()).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.long().cpu().numpy())
            
        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        f1 = self._calculate_f1(all_preds, all_labels)
        
        return {'loss': avg_loss, 'accuracy': accuracy, 'f1': f1}
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate the model
        
        Args:
            dataloader: Validation/test data loader
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                text_features = batch[0].to(self.device)
                image_features = batch[1].to(self.device)
                labels = batch[2].to(self.device)
                
                # Convert labels to float for BCE loss
                if self.loss_type == 'bce':
                    labels = labels.float()
                
                # Forward pass
                outputs = self.model(text_features, image_features)
                loss = self.criterion(outputs, labels)
                
                # Metrics
                total_loss += loss.item()
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels.long()).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.long().cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        f1 = self._calculate_f1(all_preds, all_labels)
        
        return {
            'loss': avg_loss, 
            'accuracy': accuracy, 
            'f1': f1,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
    
    def train(self, 
              train_loader: DataLoader, 
              val_loader: DataLoader, 
              num_epochs: int = 10,
              checkpoint_dir: Optional[str] = None) -> Dict[str, List[float]]:
        """Train the model
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            checkpoint_dir: Directory to save checkpoints
            
        Returns:
            Training history
        """
        best_val_f1 = 0
        checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        
        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                       f"Acc: {train_metrics['accuracy']:.4f}, "
                       f"F1: {train_metrics['f1']:.4f}")
            
            # Validate
            val_metrics = self.evaluate(val_loader)
            logger.info(f"Val - Loss: {val_metrics['loss']:.4f}, "
                       f"Acc: {val_metrics['accuracy']:.4f}, "
                       f"F1: {val_metrics['f1']:.4f}")
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['val_f1'].append(val_metrics['f1'])
            
            # Update scheduler
            self.scheduler.step(val_metrics['loss'])
            
            # Save checkpoint
            if checkpoint_dir and val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                self.save_checkpoint(checkpoint_dir / 'best_model.pt')
                logger.info(f"Best model saved with F1: {best_val_f1:.4f}")
                
        return self.history
    
    def save_checkpoint(self, path: Path):
        """Save model checkpoint
        
        Args:
            path: Path to save checkpoint
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")
        
    def load_checkpoint(self, path: Path):
        """Load model checkpoint
        
        Args:
            path: Path to load checkpoint from
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        logger.info(f"Checkpoint loaded from {path}")
    
    def _calculate_f1(self, predictions: List[int], labels: List[int]) -> float:
        """Calculate F1 score
        
        Args:
            predictions: List of predictions
            labels: List of true labels
            
        Returns:
            F1 score
        """
        from sklearn.metrics import f1_score
        return f1_score(labels, predictions, average='weighted')
    
    def _calculate_roc_auc(self, probabilities: List[List[float]], labels: List[int]) -> float:
        """Calculate ROC AUC score
        
        Args:
            probabilities: List of prediction probabilities
            labels: List of true labels
            
        Returns:
            ROC AUC score
        """
        from sklearn.metrics import roc_auc_score
        
        # Get probability of positive class (class 1)
        probs_positive = [p[1] if len(p) > 1 else p[0] for p in probabilities]
        
        try:
            auc = roc_auc_score(labels, probs_positive)
            return auc
        except Exception as e:
            logger.warning(f"Could not calculate ROC AUC: {e}")
            return 0.0
    
    def evaluate_all_splits(self, 
                           train_loader: DataLoader, 
                           val_loader: DataLoader, 
                           test_loader: DataLoader) -> Dict[str, Dict[str, float]]:
        """Evaluate model on all splits (train, val, test)
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            
        Returns:
            Dictionary containing metrics for all splits
        """
        results = {}
        
        # Evaluate on train set
        logger.info("Evaluating on training set...")
        train_metrics = self.evaluate(train_loader)
        results['train'] = {
            'loss': train_metrics['loss'],
            'accuracy': train_metrics['accuracy'],
            'f1': train_metrics['f1'],
            'roc_auc': self._calculate_roc_auc(train_metrics['probabilities'], train_metrics['labels'])
        }
        
        # Evaluate on validation set
        logger.info("Evaluating on validation set...")
        val_metrics = self.evaluate(val_loader)
        results['val'] = {
            'loss': val_metrics['loss'],
            'accuracy': val_metrics['accuracy'],
            'f1': val_metrics['f1'],
            'roc_auc': self._calculate_roc_auc(val_metrics['probabilities'], val_metrics['labels'])
        }
        
        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_metrics = self.evaluate(test_loader)
        results['test'] = {
            'loss': test_metrics['loss'],
            'accuracy': test_metrics['accuracy'],
            'f1': test_metrics['f1'],
            'roc_auc': self._calculate_roc_auc(test_metrics['probabilities'], test_metrics['labels'])
        }
        
        return results
    
    def predict(self, dataloader: DataLoader) -> Tuple[List[int], List[float]]:
        """Make predictions on new data
        
        Args:
            dataloader: Data loader for prediction
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        self.model.eval()
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for batch in dataloader:
                text_features = batch[0].to(self.device)
                image_features = batch[1].to(self.device)
                
                outputs = self.model(text_features, image_features)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        return all_preds, all_probs


def get_classifier(classifier_type: str = 'dnn',
                  text_dim: int = 768,
                  image_dim: int = 2048,
                  num_classes: int = 2,
                  **kwargs) -> nn.Module:
    """Factory function to get a classifier
    
    Args:
        classifier_type: Type of classifier ('dnn', 'lstm')
        text_dim: Dimension of text features
        image_dim: Dimension of image features
        num_classes: Number of classes
        **kwargs: Additional arguments
        
    Returns:
        Classifier model
    """
    if classifier_type == 'dnn':
        hidden_dims = kwargs.get('hidden_dims', [512, 256, 128])
        dropout = kwargs.get('dropout', 0.3)
        return MultimodalDNNClassifier(
            text_dim, image_dim, hidden_dims, num_classes, dropout
        )
    elif classifier_type == 'lstm':
        hidden_dim = kwargs.get('hidden_dim', 256)
        num_layers = kwargs.get('num_layers', 2)
        dropout = kwargs.get('dropout', 0.3)
        return MultimodalLSTMClassifier(
            text_dim, image_dim, hidden_dim, num_layers, num_classes, dropout
        )
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")


if __name__ == "__main__":
    # Test the classifier
    batch_size = 4
    text_dim = 768
    image_dim = 2048
    
    # Create sample data
    text_features = np.random.randn(batch_size, text_dim)
    image_features = np.random.randn(batch_size, image_dim)
    labels = np.random.randint(0, 2, batch_size)
    
    # Create dataset and dataloader
    dataset = MultimodalDataset(text_features, image_features, labels)
    dataloader = DataLoader(dataset, batch_size=2)
    
    # Test DNN classifier
    model = get_classifier('dnn', text_dim, image_dim)
    print(f"DNN Classifier: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test LSTM classifier
    model = get_classifier('lstm', text_dim, image_dim)
    print(f"LSTM Classifier: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test trainer with BCE loss
    trainer = Trainer(model, device='cpu', loss_type='bce')
    metrics = trainer.evaluate(dataloader)
    print(f"Evaluation metrics: {metrics}")
