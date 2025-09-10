import streamlit as st
import torch
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import AdvancedLanguageModel
from src.utils import AdvancedTokenizer
from configs.model_config import ModelConfig

@st.cache_resource
def load_model_and_tokenizer():
    """Load trained model and tokenizer"""
    try:
        # Load tokenizer
        tokenizer = AdvancedTokenizer()
        tokenizer.load('checkpoints/tokenizer.json')
        
        # Load model
        config = ModelConfig()
        config.VOCAB_SIZE = len(tokenizer.word2idx)
        
        model = AdvancedLanguageModel(
            vocab_size=config.VOCAB_SIZE,
            embedding_dim=config.EMBEDDING_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS,
            hidden_dim=config.HIDDEN_DIM,
            max_seq_len=config.MAX_SEQ_LEN,
            dropout=config.DROPOUT_RATE
        )
        
        # Load trained weights
        checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def main():
    st.title("🤖 Advanced Language Model Demo")
    st.markdown("---")
    
    # Sidebar configuration
    st.sidebar.header("Generation Parameters")
    temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
    top_k = st.sidebar.slider("Top-K", 1, 100, 50)
    top_p = st.sidebar.slider("Top-P", 0.1, 1.0, 0.9, 0.1)
    max_length = st.sidebar.slider("Max Length", 10, 200, 100)
    
    # Load model
    with st.spinner("Loading model..."):
        model, tokenizer = load_model_and_tokenizer()
    
    if model is None or tokenizer is None:
        st.error("Failed to load model. Please ensure the model is trained and saved properly.")
        return
    
    st.success("Model loaded successfully!")
    
    # Input section
    st.header("Text Generation")
    prompt = st.text_area(
        "Enter your prompt:",
        value="The future of artificial intelligence",
        height=100,
        help="Enter a prompt to generate text from"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        generate_button = st.button("Generate Text", type="primary")
    
    with col2:
        if st.button("Clear"):
            st.rerun()
    
    # Generation
    if generate_button and prompt.strip():
        with st.spinner("Generating text..."):
            try:
                # Tokenize input
                input_tokens = tokenizer.encode(prompt.strip())
                input_tensor = torch.tensor([input_tokens])
                
                # Generate
                with torch.no_grad():
                    generated = model.generate(
                        input_tensor,
                        max_length=max_length,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p
                    )
                
                # Decode output
                generated_text = tokenizer.decode(generated[0].tolist())
                
                # Display results
                st.header("Generated Text")
                st.markdown("### Output:")
                st.text_area("", value=generated_text, height=200, disabled=True)
                
                # Statistics
                st.markdown("### Statistics:")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Input Length", len(input_tokens))
                with col2:
                    st.metric("Output Length", len(generated[0]))
                with col3:
                    st.metric("Words Generated", len(generated_text.split()) - len(prompt.split()))
                
            except Exception as e:
                st.error(f"Error generating text: {e}")
    
    # Model information
    with st.expander("Model Information"):
        if model is not None:
            param_count = sum(p.numel() for p in model.parameters())
            st.write(f"**Parameters:** {param_count:,}")
            st.write(f"**Vocabulary Size:** {len(tokenizer.word2idx):,}")
            st.write(f"**Embedding Dimension:** {model.embedding_dim}")
            st.write(f"**Number of Layers:** {len(model.transformer_blocks)}")

if __name__ == "__main__":
    main()
