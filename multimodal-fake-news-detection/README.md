# Multimodal Fake News Detection

A comprehensive M.Sc. CS project implementing a deep learning system for detecting fake news using both text and image analysis.

## 📋 Project Overview

This project implements a multimodal fake news detection system that combines Natural Language Processing (NLP) and Computer Vision techniques to identify misinformation in news articles. The system analyzes both textual content and accompanying images to make accurate predictions.

## 🏗️ Architecture

The project follows a modular OBE (Outcome-Based Education) aligned architecture:

```
├── config.py                    # Configuration settings
├── main.py                      # Main training script
├── requirements.txt             # Dependencies
│
├── data_acquisition/           # Data Collection & Preprocessing
│   ├── dataset_downloader.py   # Dataset downloading & preprocessing
│   └── __init__.py
│
├── text_features/              # Textual Feature Extraction
│   ├── text_encoder.py        # BERT/RoBERTa encoders
│   └── __init__.py
│
├── visual_features/            # Visual Feature Extraction
│   ├── image_encoder.py       # ResNet-50/ViT encoders
│   └── __init__.py
│
├── fusion/                     # Multimodal Fusion
│   ├── multimodal_fusion.py   # Various fusion strategies
│   └── __init__.py
│
├── training/                   # Classification & Training
│   ├── trainer.py             # Training loop & evaluation
│   └── __init__.py
│
├── evaluation/                 # Evaluation & Metrics
│   ├── evaluator.py           # Metrics & visualization
│   └── __init__.py
│
├── deployment/                # Deployment
│   ├── flask_app.py           # Flask REST API
│   ├── streamlit_app.py       # Streamlit web app
│   ├── templates/             # HTML templates
│   │   └── index.html
│   └── __init__.py
│
└── logs/                      # Training logs (generated)
```

## 🚀 Features

### Data Acquisition
- Support for multiple datasets (Fakeddit, GossipCop, PolitiFact)
- Automatic data preprocessing and splitting
- Sample data generation for testing

### Text Analysis
- **BERT** encoder for semantic text understanding
- **RoBERTa** encoder as an alternative
- Captures meaning beyond basic TF-IDF

### Image Analysis
- **ResNet-50** for image feature extraction
- **Vision Transformer (ViT)** as an alternative
- Detects image manipulations

### Multimodal Fusion
- **Concatenation** fusion
- **Attention**-based fusion
- **Early** fusion
- **Late** fusion
- **Gated** fusion

### Classification
- **DNN** classifier
- **LSTM** classifier option

### Evaluation
- Accuracy, Precision, Recall, F1 Score
- ROC AUC curves
- Confusion matrix visualization
- Model comparison tools

### Deployment
- **Flask** REST API
- **Streamlit** interactive web app

## 📦 Installation

1. Clone the repository:
```
bash
git clone <repository-url>
cd multimodal-fake-news-detection
```

2. Create a virtual environment:
```
bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```
bash
pip install -r requirements.txt
```

## 🏃 Quick Start

### Option 1: Prepare Sample Data and Train
```
bash
python main.py --prepare_data --epochs 10 --batch_size 32
```

### Option 2: Train with Custom Data
```
bash
python main.py --data_dir /path/to/your/data --epochs 10
```

### Option 3: Run Flask API
```
bash
cd deployment
python flask_app.py
```

Then open http://localhost:5000 in your browser.

### Option 4: Run Streamlit App
```
bash
cd deployment
streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser.

## 📊 Expected Performance

Based on recent research papers, the multimodal approach can achieve:
- **Accuracy**: >85%
- **F1 Score**: >85%
- **ROC AUC**: >90%

Performance depends on:
- Quality and size of training data
- Choice of encoders (BERT vs RoBERTa, ResNet-50 vs ViT)
- Fusion method selection

## 🎯 Project Structure (OBE Aligned)

| Module | Description | Learning Outcomes |
|--------|-------------|-------------------|
| Data Acquisition | Collect and preprocess multimodal datasets | LO1, LO2 |
| Text Features | Extract semantic features using transformers | LO3 |
| Visual Features | Extract visual features using CNNs | LO4 |
| Fusion | Combine multimodal features | LO5 |
| Classification | Train classifier with backpropagation | LO6 |
| Evaluation | Measure performance with metrics | LO7 |
| Deployment | Create web interface for prediction | LO8 |

## 🔧 Configuration

Edit `config.py` to customize:
- Dataset paths
- Model hyperparameters
- Training settings
- Evaluation metrics

## 📝 Usage Examples

### Python API
```
python
from text_features import get_text_encoder
from visual_features import get_image_encoder
from fusion import get_fusion_module

# Initialize encoders
text_encoder = get_text_encoder('bert', device='cuda')
image_encoder = get_image_encoder('resnet50', device='cuda')

# Extract features
text_features = text_encoder.extract_single("News text...")
image_features = image_encoder.extract_single("image.jpg")

# Make prediction
classifier = MultimodalClassifier(text_dim=768, image_dim=2048)
prediction = classifier(text_features, image_features)
```

### REST API
```
python
import requests

response = requests.post('http://localhost:5000/predict', json={
    "text": "Breaking news story...",
    "image_path": "path/to/image.jpg"
})

result = response.json()
print(result['prediction'], result['confidence'])
```

## 📚 Datasets

The project supports:
- **Fakeddit**: Multimodal fake news dataset
- **GossipCop**: Celebrity fake news dataset
- **PolitiFact**: Political fact-checking dataset

## 🔬 Innovation for Chennai Context

For regional language fake news detection:
- Add Tamil/Hindi text support
- Include region-specific image datasets
- Fine-tune models on local data

## 📄 License

This project is for educational purposes.

## 🙏 Acknowledgments

- BERT: Devlin et al.
- ResNet-50: He et al.
- Vision Transformer: Dosovitskiy et al.
