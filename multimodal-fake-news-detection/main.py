"""
Main Training Script for Multimodal Fake News Detection
Complete pipeline from data loading to model training and evaluation
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config import DatasetConfig, ModelConfig, LoggingConfig
from data_acquisition import DataPreprocessor, prepare_sample_data
from text_features import get_text_encoder
from visual_features import get_image_encoder
from fusion import MultimodalClassifier, get_fusion_module
from training import MultimodalDataset, Trainer, get_classifier
from evaluation import Evaluator

# Configure logging
logging.basicConfig(
    level=LoggingConfig.LOG_LEVEL,
    format=LoggingConfig.LOG_FORMAT,
    handlers=[
        logging.FileHandler(LoggingConfig.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Multimodal Fake News Detection')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Directory containing data')
    parser.add_argument('--prepare_data', action='store_true',
                       help='Prepare sample data if no dataset available')
    
    # Model arguments
    parser.add_argument('--text_encoder', type=str, default='bert',
                       choices=['bert', 'roberta'],
                       help='Text encoder type')
    parser.add_argument('--image_encoder', type=str, default='resnet50',
                       choices=['resnet50', 'vit'],
                       help='Image encoder type')
    parser.add_argument('--fusion', type=str, default='concatenate',
                       choices=['concatenate', 'attention', 'early', 'late', 'gated'],
                       help='Fusion method')
    parser.add_argument('--classifier', type=str, default='dnn',
                       choices=['dnn', 'lstm'],
                       help='Classifier type')
    parser.add_argument('--loss_type', type=str, default='bce',
                       choices=['bce', 'cross_entropy'],
                       help='Loss type: bce for binary cross-entropy, cross_entropy for multi-class')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--save_dir', type=str, default='models',
                       help='Directory to save models')
    
    return parser.parse_args()


def extract_features(texts, images, text_encoder, image_encoder, device):
    """Extract features from texts and images
    
    Args:
        texts: List of text strings
        images: List of image paths
        text_encoder: Text feature extractor
        image_encoder: Image feature extractor
        device: Device to run on
        
    Returns:
        Tuple of (text_features, image_features)
    """
    logger.info("Extracting text features...")
    text_features = text_encoder.extract_features(
        texts, 
        batch_size=32,
        show_progress=True
    )
    
    logger.info("Extracting image features...")
    # Handle missing images
    valid_images = []
    valid_indices = []
    for i, img_path in enumerate(images):
        if img_path and os.path.exists(img_path):
            valid_images.append(img_path)
            valid_indices.append(i)
    
    if valid_images:
        image_features = image_encoder.extract_features(
            valid_images,
            batch_size=32,
            show_progress=True
        )
        
        # Create full array with zeros for missing images
        full_image_features = np.zeros((len(images), image_encoder.embedding_dim))
        for idx, features in zip(valid_indices, image_features):
            full_image_features[idx] = features
    else:
        # No valid images, use zeros
        full_image_features = np.zeros((len(images), image_encoder.embedding_dim))
    
    return text_features, full_image_features


def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*60)
    logger.info("MULTIMODAL FAKE NEWS DETECTION - TRAINING")
    logger.info("="*60)
    logger.info(f"Loss type: {args.loss_type}")
    logger.info(f"Classifier: {args.classifier}")
    
    # Step 1: Prepare data
    logger.info("\n[STEP 1] Preparing data...")
    data_dir = Path(args.data_dir)
    
    if args.prepare_data:
        logger.info("Preparing sample data...")
        prepare_sample_data(data_dir)
    
    # Load dataset
    train_path = data_dir / 'splits' / 'train.csv'
    val_path = data_dir / 'splits' / 'val.csv'
    test_path = data_dir / 'splits' / 'test.csv'
    
    if not all(p.exists() for p in [train_path, val_path, test_path]):
        logger.warning("Dataset not found. Creating sample data...")
        prepare_sample_data(data_dir)
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    logger.info(f"Train samples: {len(train_df)}")
    logger.info(f"Val samples: {len(val_df)}")
    logger.info(f"Test samples: {len(test_df)}")
    
    # Step 2: Extract features
    logger.info("\n[STEP 2] Loading feature extractors...")
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    text_encoder = get_text_encoder(
        encoder_type=args.text_encoder,
        device=device
    )
    
    image_encoder = get_image_encoder(
        encoder_type=args.image_encoder,
        device=device
    )
    
    logger.info(f"Text encoder embedding dim: {text_encoder.embedding_dim}")
    logger.info(f"Image encoder embedding dim: {image_encoder.embedding_dim}")
    
    # Extract features for each split
    logger.info("\nExtracting features for training set...")
    train_text, train_image = extract_features(
        train_df['text'].tolist(),
        train_df.get('image_path', [None]*len(train_df)).tolist(),
        text_encoder, image_encoder, device
    )
    train_labels = train_df['label'].values
    
    logger.info("\nExtracting features for validation set...")
    val_text, val_image = extract_features(
        val_df['text'].tolist(),
        val_df.get('image_path', [None]*len(val_df)).tolist(),
        text_encoder, image_encoder, device
    )
    val_labels = val_df['label'].values
    
    logger.info("\nExtracting features for test set...")
    test_text, test_image = extract_features(
        test_df['text'].tolist(),
        test_df.get('image_path', [None]*len(test_df)).tolist(),
        text_encoder, image_encoder, device
    )
    test_labels = test_df['label'].values
    
    # Step 3: Create datasets and dataloaders
    logger.info("\n[STEP 3] Creating datasets and dataloaders...")
    
    train_dataset = MultimodalDataset(train_text, train_image, train_labels)
    val_dataset = MultimodalDataset(val_text, val_image, val_labels)
    test_dataset = MultimodalDataset(test_text, test_image, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    # Step 4: Create model
    logger.info("\n[STEP 4] Creating model...")
    
    text_dim = text_encoder.embedding_dim
    image_dim = image_encoder.embedding_dim
    
    # Create classifier using fusion module + classification head
    fusion = get_fusion_module(
        fusion_type=args.fusion,
        text_dim=text_dim,
        image_dim=image_dim,
        output_dim=256,
        dropout=ModelConfig.DROPOUT
    )
    
    classifier = torch.nn.Sequential(
        fusion,
        torch.nn.Linear(256, 2)
    )
    
    logger.info(f"Classifier created with {sum(p.numel() for p in classifier.parameters())} parameters")
    
    # Step 5: Train model
    logger.info("\n[STEP 5] Training model...")
    
    trainer = Trainer(
        model=classifier,
        device=device,
        learning_rate=args.lr,
        weight_decay=ModelConfig.WEIGHT_DECAY,
        loss_type=args.loss_type
    )
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        checkpoint_dir=save_dir
    )
    
    # Step 6: Evaluate on all splits (train, val, test)
    logger.info("\n[STEP 6] Evaluating on all splits...")
    
    all_results = trainer.evaluate_all_splits(train_loader, val_loader, test_loader)
    
    # Print results for each split
    logger.info("\n" + "="*60)
    logger.info("EVALUATION RESULTS")
    logger.info("="*60)
    
    for split_name, metrics in all_results.items():
        logger.info(f"\n{split_name.upper()} Split:")
        logger.info(f"  Loss:    {metrics['loss']:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        logger.info(f"  ROC AUC:  {metrics['roc_auc']:.4f}")
    
    # Evaluate with Evaluator class on test set
    test_results = trainer.evaluate(test_loader)
    evaluator = Evaluator(class_names=['Real', 'Fake'])
    evaluator.evaluate(
        test_results['predictions'],
        test_results['labels'],
        [p[1] for p in test_results['probabilities']]  # Probability of fake class
    )
    evaluator.print_results()
    evaluator.plot_confusion_matrix(output_dir=str(save_dir), show=False)
    evaluator.plot_roc_curve(output_dir=str(save_dir), show=False)
    
    # Save final model
    final_model_path = save_dir / 'final_model.pt'
    torch.save(classifier.state_dict(), final_model_path)
    logger.info(f"Model saved to {final_model_path}")
    
    # Save evaluation results
    import json
    results_path = save_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Evaluation results saved to {results_path}")
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
