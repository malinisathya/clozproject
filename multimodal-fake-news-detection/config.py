"""
Configuration file for Multimodal Fake News Detection Project
"""

import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Dataset Configuration
class DatasetConfig:
    """Configuration for dataset parameters"""
    # Dataset names
    FAKEDDIT = 'fakeddit'
    GOSSIPCOP = 'gossipcop'
    POLITIFACT = 'politifact'
    
    # Default dataset
    DEFAULT_DATASET = GOSSIPCOP
    
    # Text parameters
    MAX_TEXT_LENGTH = 256
    TEXT_EMBEDDING_DIM = 768  # BERT default
    
    # Image parameters
    IMAGE_SIZE = (224, 224)
    IMAGE_CHANNELS = 3
    IMAGE_EMBEDDING_DIM = 2048  # ResNet-50 default
    
    # Batch size
    BATCH_SIZE = 32
    
    # Train/Val/Test split ratios
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15

# Model Configuration
class ModelConfig:
    """Configuration for model parameters"""
    
    # Text encoder options
    BERT = 'bert-base-uncased'
    ROBERTA = 'roberta-base'
    DEFAULT_TEXT_ENCODER = BERT
    
    # Image encoder options
    RESNET50 = 'resnet50'
    VIT = 'vit-base-patch16-224'
    DEFAULT_IMAGE_ENCODER = RESNET50
    
    # Fusion options
    FUSION_CONCATENATE = 'concatenate'
    FUSION_ATTENTION = 'attention'
    FUSION_EARLY = 'early'
    FUSION_LATE = 'late'
    DEFAULT_FUSION = FUSION_CONCATENATE
    
    # Classifier hidden dimensions
    CLASSIFIER_HIDDEN_DIMS = [512, 256]
    DROPOUT = 0.3
    
    # Training parameters
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    WEIGHT_DECAY = 0.01
    WARMUP_STEPS = 500
    
    # Device configuration
    DEVICE = 'cuda'  # Use 'cuda' for GPU, 'cpu' for CPU
    SEED = 42

# Evaluation Configuration
class EvalConfig:
    """Configuration for evaluation metrics"""
    METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    CONFUSION_MATRIX = True
    VISUALIZE_PREDICTIONS = True
    
    # Threshold for classification
    DEFAULT_THRESHOLD = 0.5

# Export Configuration
class ExportConfig:
    """Configuration for model export"""
    EXPORT_FORMAT = 'torchscript'
    EXPORT_PATH = os.path.join(MODELS_DIR, 'exported_model')
    DEMO_PORT = 8501  # Streamlit default port

# Logging Configuration
class LoggingConfig:
    """Configuration for logging"""
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_FILE = os.path.join(LOGS_DIR, 'training.log')
    SAVE_CHECKPOINTS = True
    CHECKPOINT_FREQUENCY = 1  # Save every N epochs
