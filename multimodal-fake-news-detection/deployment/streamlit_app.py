"""
Streamlit Web App for Multimodal Fake News Detection
"""

import streamlit as st
import torch
import numpy as np
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from text_features import get_text_encoder
from visual_features import get_image_encoder
from fusion import get_fusion_module

# Page configuration
st.set_page_config(
    page_title="Multimodal Fake News Detector",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
    st.session_state.text_encoder = None
    st.session_state.image_encoder = None
    st.session_state.classifier = None
    st.session_state.device = None


@st.cache_resource
def load_models():
    """Load all models (cached)"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load text encoder
    text_encoder = get_text_encoder(encoder_type='bert', device=str(device))
    
    # Load image encoder
    image_encoder = get_image_encoder(encoder_type='resnet50', device=str(device))
    
    # Load classifier
    text_dim = text_encoder.embedding_dim
    image_dim = image_encoder.embedding_dim
    
    fusion = get_fusion_module(
        fusion_type='concatenate',
        text_dim=text_dim,
        image_dim=image_dim,
        output_dim=256,
        dropout=0.3
    )
    
    classifier = torch.nn.Sequential(
        fusion,
        torch.nn.Linear(256, 2)
    )
    
    classifier.to(device)
    classifier.eval()
    
    return text_encoder, image_encoder, classifier, device


def predict_fake_news(text, image=None, text_encoder=None, image_encoder=None, 
                     classifier=None, device=None):
    """Predict if news is fake or real"""
    
    # Extract text features
    text_features = text_encoder.extract_single(text)
    text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(device)
    
    # Extract image features if available
    if image is not None:
        image_features = image_encoder.extract_from_pil([image])
    else:
        # Use zero features if no image
        image_features = np.zeros((1, image_encoder.embedding_dim))
        
    image_tensor = torch.FloatTensor(image_features).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = classifier(text_tensor, image_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    
    return pred_class, probs[0].cpu().numpy()


def main():
    """Main Streamlit app"""
    
    # Header
    st.title("🔍 Multimodal Fake News Detector")
    st.markdown("""
    This application uses deep learning to detect fake news by analyzing both 
    **text** and **images** from news articles.
    
    ---
    """)
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Model settings
    st.sidebar.subheader("Model Settings")
    text_model = st.sidebar.selectbox(
        "Text Encoder",
        ["bert", "roberta"],
        index=0,
        help="Choose the text encoding model"
    )
    
    image_model = st.sidebar.selectbox(
        "Image Encoder",
        ["resnet50", "vit"],
        index=0,
        help="Choose the image encoding model"
    )
    
    fusion_method = st.sidebar.selectbox(
        "Fusion Method",
        ["concatenate", "attention", "early", "late", "gated"],
        index=0,
        help="Choose how to combine text and image features"
    )
    
    # About section
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ About")
    st.sidebar.info("""
    **M.Sc. CS Project**
    
    Multimodal Fake News Detection using NLP and Computer Vision fusion.
    
    Models: BERT + ResNet-50
    """)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Input")
        
        # Text input
        st.markdown("### News Article Text")
        text_input = st.text_area(
            "Enter the news article text:",
            height=200,
            placeholder="Paste the news article or claim here..."
        )
        
        # Image input
        st.markdown("### Image (Optional)")
        image_file = st.file_uploader(
            "Upload an image related to the news:",
            type=['jpg', 'jpeg', 'png']
        )
        
        image = None
        if image_file:
            from PIL import Image
            image = Image.open(image_file)
            st.image(image, caption="Uploaded Image", width=300)
        
    with col2:
        st.subheader("📊 Results")
        
        # Predict button
        if st.button("🔎 Analyze News", type="primary", use_container_width=True):
            if not text_input:
                st.error("Please enter some text to analyze!")
            else:
                with st.spinner("Loading models and analyzing..."):
                    try:
                        # Load models
                        if not st.session_state.models_loaded:
                            (st.session_state.text_encoder, 
                             st.session_state.image_encoder, 
                             st.session_state.classifier,
                             st.session_state.device) = load_models()
                            st.session_state.models_loaded = True
                        
                        # Make prediction
                        pred_class, probs = predict_fake_news(
                            text_input,
                            image,
                            st.session_state.text_encoder,
                            st.session_state.image_encoder,
                            st.session_state.classifier,
                            st.session_state.device
                        )
                        
                        # Display results
                        labels = ["Real", "Fake"]
                        prediction = labels[pred_class]
                        confidence = probs[pred_class]
                        
                        # Color based on prediction
                        if pred_class == 1:  # Fake
                            color = "red"
                            emoji = "⚠️"
                        else:  # Real
                            color = "green"
                            emoji = "✅"
                        
                        st.markdown(f"""
                        <div style="padding: 20px; border-radius: 10px; background-color: {color}20; text-align: center;">
                            <h2 style="color: {color}; margin: 0;">{emoji} {prediction}</h2>
                            <p style="font-size: 18px;">Confidence: {confidence:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Probability bars
                        st.markdown("### Probability Distribution")
                        
                        st.progress(probs[0])
                        st.caption(f"Real: {probs[0]:.2%}")
                        
                        st.progress(probs[1])
                        st.caption(f"Fake: {probs[1]:.2%}")
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        st.info("Please ensure all required packages are installed.")
    
    # Information section
    st.markdown("---")
    st.subheader("📚 Information")
    
    info_col1, info_col2, info_col3 = st.columns(3)
    
    with info_col1:
        st.info("""
        ### Text Analysis
        Uses **BERT** or **RoBERTa** to extract semantic features from the text, 
        capturing meaning beyond basic TF-IDF.
        """)
    
    with info_col2:
        st.info("""
        ### Image Analysis
        Uses **ResNet-50** or **ViT** to extract visual features and detect 
        image manipulations or suspicious content.
        """)
    
    with info_col3:
        st.info("""
        ### Multimodal Fusion
        Combines text and image features using advanced fusion techniques 
        for accurate fake news detection.
        """)


if __name__ == "__main__":
    main()
