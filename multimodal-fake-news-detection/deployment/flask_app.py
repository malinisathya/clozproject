"""
Flask API for Multimodal Fake News Detection
"""

from flask import Flask, request, jsonify, render_template
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Any
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates')

# Global variables
text_encoder = None
image_encoder = None
classifier = None
device = None
demo_mode = False
torch = None


def initialize_models(model_path: str = None):
    """Initialize all models
    
    Args:
        model_path: Path to trained model checkpoint
    """
    global text_encoder, image_encoder, classifier, device, demo_mode, torch
    
    # Try to import torch
    try:
        import torch as torch_module
        torch = torch_module
    except ImportError:
        logger.warning("PyTorch not installed. Running in demo mode.")
        demo_mode = True
        return
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    try:
        from text_features import get_text_encoder
        from visual_features import get_image_encoder
        from fusion import get_fusion_module
        
        # Initialize text encoder
        logger.info("Loading text encoder...")
        text_encoder = get_text_encoder(encoder_type='bert', device=str(device))
        
        # Initialize image encoder
        logger.info("Loading image encoder...")
        image_encoder = get_image_encoder(encoder_type='resnet50', device=str(device))
        
        # Initialize classifier
        logger.info("Loading classifier...")
        text_dim = text_encoder.embedding_dim  # 768 for BERT
        image_dim = image_encoder.embedding_dim  # 2048 for ResNet50
        
        classifier = get_fusion_module(
            fusion_type='concatenate',
            text_dim=text_dim,
            image_dim=image_dim,
            output_dim=256,
            dropout=0.3
        )
        
        # Add classification head
        classifier = torch.nn.Sequential(
            classifier,
            torch.nn.Linear(256, 2)
        )
        
        # Load trained weights if available
        if model_path and Path(model_path).exists():
            classifier.load_state_dict(torch.load(model_path, map_location=device))
            logger.info(f"Loaded model from {model_path}")
        
        classifier.to(device)
        classifier.eval()
        
        logger.info("All models initialized successfully!")
        demo_mode = False
        
    except Exception as e:
        logger.warning(f"Failed to initialize ML models: {e}")
        logger.warning("Running in demo mode with random predictions")
        demo_mode = True


def simple_predict(text: str) -> dict:
    """Simple prediction for demo mode
    
    Uses a simple heuristic based on text length and keywords
    """
    text_lower = text.lower()
    
    # Fake news indicators
    fake_keywords = ['shocking', 'break', 'exclusive', 'you won\'t believe', 
                     'must share', 'click here', '100% free', 'act now',
                     'miracle', 'unbelievable', 'secret revealed', 'urgent',
                     'wow', 'incredible', 'bombshell', 'leaked', 'scandal',
                     'government lies', 'media hides', 'truth exposed']
    
    # Real news indicators  
    real_keywords = ['according to', 'report says', 'study shows', 
                     'researchers', 'officials said', 'press release',
                     'announced', 'confirmed', 'investigation', 'court',
                     'meeting', 'policy', 'official statement', 'data shows']
    
    fake_score = sum(1 for kw in fake_keywords if kw in text_lower)
    real_score = sum(1 for kw in real_keywords if kw in text_lower)
    
    # Add some randomness based on text
    np.random.seed(hash(text) % 2**32)
    
    if fake_score > real_score:
        fake_prob = 0.6 + np.random.random() * 0.3
    elif real_score > fake_score:
        fake_prob = 0.2 + np.random.random() * 0.3
    else:
        fake_prob = 0.3 + np.random.random() * 0.4
    
    fake_prob = min(0.95, max(0.05, fake_prob))
    
    return {
        'prediction': 'Fake' if fake_prob > 0.5 else 'Real',
        'confidence': fake_prob if fake_prob > 0.5 else 1 - fake_prob,
        'probabilities': [1 - fake_prob, fake_prob]
    }


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Predict fake news
    
    Request JSON:
    {
        "text": "news article text...",
        "image_path": "optional image path"
    }
    
    Response JSON:
    {
        "prediction": "Fake" or "Real",
        "confidence": 0.95,
        "probabilities": [0.05, 0.95]
    }
    """
    global demo_mode, torch
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        image_path = data.get('image_path', None)
        
        if demo_mode or torch is None:
            # Use simple prediction in demo mode
            logger.info("Using demo mode prediction")
            result = simple_predict(text)
            result['demo'] = True
            return jsonify(result)
        
        # Extract text features
        text_features = text_encoder.extract_single(text)
        text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(device)
        
        # Extract image features if available
        if image_path:
            image_features = image_encoder.extract_single(image_path)
        else:
            # Use zero features if no image
            image_features = np.zeros((1, image_encoder.embedding_dim))
            
        image_tensor = torch.FloatTensor(image_features).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = classifier(text_tensor, image_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        # Prepare response
        labels = ['Real', 'Fake']
        prediction = labels[pred_class]
        confidence = probs[0][pred_class].item()
        
        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probs[0].cpu().numpy().tolist()
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        # Fallback to demo mode
        try:
            text = request.get_json().get('text', '')
            result = simple_predict(text)
            result['demo'] = True
            result['error_fallback'] = str(e)
            return jsonify(result)
        except:
            return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch predict fake news
    
    Request JSON:
    {
        "samples": [
            {"text": "...", "image_path": "..."},
            ...
        ]
    }
    
    Response JSON:
    {
        "predictions": [
            {"prediction": "Fake", "confidence": 0.95},
            ...
        ]
    }
    """
    global demo_mode, torch
    
    try:
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'Samples are required'}), 400
        
        samples = data['samples']
        results = []
        
        for sample in samples:
            text = sample.get('text', '')
            
            if demo_mode or torch is None:
                result = simple_predict(text)
                results.append({
                    'prediction': result['prediction'],
                    'confidence': result['confidence']
                })
                continue
            
            image_path = sample.get('image_path', None)
            
            # Extract features
            text_features = text_encoder.extract_single(text)
            text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(device)
            
            if image_path:
                image_features = image_encoder.extract_single(image_path)
            else:
                image_features = np.zeros((1, image_encoder.embedding_dim))
                
            image_tensor = torch.FloatTensor(image_features).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                outputs = classifier(text_tensor, image_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
            
            labels = ['Real', 'Fake']
            results.append({
                'prediction': labels[pred_class],
                'confidence': probs[0][pred_class].item()
            })
        
        return jsonify({'predictions': results})
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if not demo_mode else 'demo_mode',
        'device': str(device) if device else 'cpu',
        'models_loaded': text_encoder is not None and image_encoder is not None,
        'demo_mode': demo_mode
    })


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """Analyze text content - returns statistics, sentiment, keywords, etc.
    
    Request JSON:
    {
        "text": "news article text..."
    }
    
    Response JSON:
    {
        "statistics": {
            "word_count": 150,
            "char_count": 850,
            "sentence_count": 8,
            "avg_word_length": 5.5,
            "avg_sentence_length": 18.75
        },
        "sentiment": {
            "label": "neutral",
            "positive": 0.3,
            "negative": 0.2,
            "neutral": 0.5
        },
        "keywords": [
            {"word": "election", "score": 0.85},
            {"word": "vote", "score": 0.72}
        ],
        "readability": {
            "flesch_score": 65.5,
            "level": "medium"
        },
        "entities": [
            {"text": "John Smith", "type": "PERSON"},
            {"text": "Washington", "type": "LOCATION"}
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        
        if not text or len(text.strip()) == 0:
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        # Import NLP libraries
        try:
            from textblob import TextBlob
            from collections import Counter
            import re
            
            # Text Statistics
            words = re.findall(r'\b\w+\b', text.lower())
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            word_count = len(words)
            char_count = len(text)
            sentence_count = max(len(sentences), 1)
            avg_word_length = sum(len(w) for w in words) / max(word_count, 1)
            avg_sentence_length = word_count / max(sentence_count, 1)
            
            statistics = {
                'word_count': word_count,
                'char_count': char_count,
                'sentence_count': sentence_count,
                'avg_word_length': round(avg_word_length, 2),
                'avg_sentence_length': round(avg_sentence_length, 2)
            }
            
            # Sentiment Analysis using TextBlob
            blob = TextBlob(text)
            sentiment_polarity = blob.sentiment.polarity  # -1 to 1
            sentiment_subjectivity = blob.sentiment.subjectivity  # 0 to 1
            
            # Convert to positive/negative/neutral scores
            if sentiment_polarity > 0.1:
                label = 'positive'
            elif sentiment_polarity < -0.1:
                label = 'negative'
            else:
                label = 'neutral'
            
            # Normalize scores to 0-1 range
            positive = max(0, sentiment_polarity)
            negative = max(0, -sentiment_polarity)
            neutral = 1 - positive - negative
            neutral = max(0, min(1, neutral))  # Clamp to 0-1
            
            sentiment = {
                'label': label,
                'polarity': round(sentiment_polarity, 3),
                'subjectivity': round(sentiment_subjectivity, 3),
                'positive': round(0.5 + positive * 0.5, 3),
                'negative': round(0.5 + negative * 0.5, 3),
                'neutral': round(neutral, 3)
            }
            
            # Keyword Extraction (TF-IDF-like approach using word frequency)
            # Filter out common stop words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                         'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
                         'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                         'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
                         'it', 'its', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
                         'she', 'we', 'they', 'what', 'which', 'who', 'whom', 'whose',
                         'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both',
                         'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
                         'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also'}
            
            word_freq = Counter(words)
            # Filter stop words and get top keywords
            filtered_words = {word: freq for word, freq in word_freq.items() 
                            if word not in stop_words and len(word) > 2}
            
            if filtered_words:
                max_freq = max(filtered_words.values())
                # Calculate TF scores
                keywords = [{'word': word, 'score': round(freq / max_freq, 3)}
                          for word, freq in sorted(filtered_words.items(), 
                                                  key=lambda x: x[1], reverse=True)[:10]]
            else:
                keywords = []
            
            # Readability Score (Flesch Reading Ease approximation)
            # Formula: 206.835 - 1.015 * (total words / total sentences) - 84.6 * (total syllables / total words)
            # Approximate syllables per word
            def count_syllables(word):
                word = word.lower()
                vowels = 'aeiouy'
                syllable_count = 0
                prev_was_vowel = False
                for char in word:
                    is_vowel = char in vowels
                    if is_vowel and not prev_was_vowel:
                        syllable_count += 1
                    prev_was_vowel = is_vowel
                # Handle silent e
                if word.endswith('e'):
                    syllable_count -= 1
                return max(syllable_count, 1)
            
            total_syllables = sum(count_syllables(w) for w in words)
            if word_count > 0 and sentence_count > 0:
                flesch_score = 206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (total_syllables / word_count)
                flesch_score = max(0, min(100, flesch_score))  # Clamp to 0-100
                
                if flesch_score >= 80:
                    readability_level = 'easy'
                elif flesch_score >= 60:
                    readability_level = 'medium'
                elif flesch_score >= 40:
                    readability_level = 'difficult'
                else:
                    readability_level = 'very difficult'
            else:
                flesch_score = 0
                readability_level = 'N/A'
            
            readability = {
                'flesch_score': round(flesch_score, 2),
                'level': readability_level,
                'syllables': total_syllables
            }
            
            # Named Entity Recognition (Simple rule-based approach)
            # Look for capitalized words that might be entities
            entity_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
            potential_entities = re.findall(entity_pattern, text)
            
            # Filter common non-entity capitalized words
            non_entities = {'The', 'A', 'An', 'This', 'That', 'These', 'Those', 'Monday',
                           'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday',
                           'January', 'February', 'March', 'April', 'May', 'June', 'July',
                           'August', 'September', 'October', 'November', 'December'}
            
            entities = []
            seen = set()
            for entity in potential_entities:
                if entity not in non_entities and entity not in seen:
                    # Simple heuristics for entity type
                    if entity in ['USA', 'UK', 'China', 'Russia', 'India', 'Germany', 'France']:
                        entity_type = 'GPE'
                    elif any(city in entity for city in ['City', 'Town', 'Village', 'Street', 'Avenue', 'Road']):
                        entity_type = 'LOC'
                    else:
                        entity_type = 'UNKNOWN'
                    entities.append({'text': entity, 'type': entity_type})
                    seen.add(entity)
            
            entities = entities[:5]  # Limit to top 5 entities
            
            return jsonify({
                'statistics': statistics,
                'sentiment': sentiment,
                'keywords': keywords,
                'readability': readability,
                'entities': entities
            })
            
        except ImportError as e:
            logger.warning(f"Text analysis libraries not available: {e}")
            # Return basic analysis without advanced features
            words = text.split()
            statistics = {
                'word_count': len(words),
                'char_count': len(text),
                'sentence_count': len(re.split(r'[.!?]+', text)),
                'avg_word_length': round(sum(len(w) for w in words) / max(len(words), 1), 2),
                'avg_sentence_length': 0
            }
            
            # Simple sentiment based on keyword matching
            positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'happy', 'love']
            negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 'sad', 'angry', 'worst']
            
            text_lower = text.lower()
            pos_count = sum(1 for w in positive_words if w in text_lower)
            neg_count = sum(1 for w in negative_words if w in text_lower)
            
            if pos_count > neg_count:
                label = 'positive'
            elif neg_count > pos_count:
                label = 'negative'
            else:
                label = 'neutral'
            
            sentiment = {
                'label': label,
                'positive': 0.5,
                'negative': 0.5,
                'neutral': 0.5
            }
            
            return jsonify({
                'statistics': statistics,
                'sentiment': sentiment,
                'keywords': [],
                'readability': {'flesch_score': 0, 'level': 'N/A'},
                'entities': []
            })
            
    except Exception as e:
        logger.error(f"Text analysis error: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Initialize models
    initialize_models()
    
    if demo_mode:
        print("=" * 50)
        print("WARNING: Running in DEMO MODE")
        print("ML models could not be loaded (PyTorch not installed).")
        print("Using simple heuristic-based predictions.")
        print("=" * 50)
    
    # Run app
    app.run(host='0.0.0.0', port=5000, debug=True)
