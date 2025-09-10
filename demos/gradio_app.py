import gradio as gr
import torch
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import AdvancedLanguageModel
from src.utils import AdvancedTokenizer
from configs.model_config import ModelConfig

# Global variables for model and tokenizer
model = None
tokenizer = None

def load_model():
    """Load the trained model and tokenizer"""
    global model, tokenizer
    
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
        
        return "✅ Model loaded successfully!"
    except Exception as e:
        return f"❌ Error loading model: {e}"

def generate_text(prompt, temperature, top_k, top_p, max_length):
    """Generate text using the loaded model"""
    global model, tokenizer
    
    if model is None or tokenizer is None:
        return "❌ Please load the model first!", ""
    
    if not prompt.strip():
        return "❌ Please enter a prompt!", ""
    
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
        
        # Create statistics
        stats = f"""
        **Generation Statistics:**
        - Input tokens: {len(input_tokens)}
        - Output tokens: {len(generated[0])}
        - Words generated: {len(generated_text.split()) - len(prompt.split())}
        - Temperature: {temperature}
        - Top-K: {top_k}
        - Top-P: {top_p}
        """
        
        return generated_text, stats
        
    except Exception as e:
        return f"❌ Error generating text: {e}", ""

def get_model_info():
    """Get model information"""
    global model, tokenizer
    
    if model is None or tokenizer is None:
        return "❌ Model not loaded"
    
    param_count = sum(p.numel() for p in model.parameters())
    
    info = f"""
    **Model Information:**
    - Total Parameters: {param_count:,}
    - Vocabulary Size: {len(tokenizer.word2idx):,}
    - Embedding Dimension: {model.embedding_dim}
    - Number of Transformer Layers: {len(model.transformer_blocks)}
    - Number of Attention Heads: {model.transformer_blocks[0].attention.num_heads if model.transformer_blocks else 'N/A'}
    - Maximum Sequence Length: {model.max_seq_len}
    """
    
    return info

# Create Gradio interface
def create_interface():
    with gr.Blocks(
        title="Advanced Language Model Demo",
        theme=gr.themes.Soft()
    ) as demo:
        
        gr.Markdown("# 🤖 Advanced Transformer Language Model")
        gr.Markdown("Generate text using a custom-trained transformer model with advanced sampling techniques.")
        
        with gr.Tab("Text Generation"):
            with gr.Row():
                with gr.Column(scale=2):
                    prompt_input = gr.Textbox(
                        label="Enter your prompt",
                        placeholder="The future of artificial intelligence...",
                        lines=3,
                        value="The future of artificial intelligence"
                    )
                    
                    generate_btn = gr.Button(
                        "🚀 Generate Text", 
                        variant="primary",
                        scale=1
                    )
                    
                with gr.Column(scale=1):
                    gr.Markdown("### Generation Parameters")
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.8,
                        step=0.1,
                        label="Temperature",
                        info="Controls randomness (higher = more creative)"
                    )
                    
                    top_k = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=50,
                        step=1,
                        label="Top-K",
                        info="Consider top K tokens"
                    )
                    
                    top_p = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        step=0.1,
                        label="Top-P",
                        info="Nucleus sampling threshold"
                    )
                    
                    max_length = gr.Slider(
                        minimum=10,
                        maximum=200,
                        value=100,
                        step=10,
                        label="Max Length",
                        info="Maximum tokens to generate"
                    )
            
            with gr.Row():
                output_text = gr.Textbox(
                    label="Generated Text",
                    lines=10,
                    max_lines=20,
                    interactive=False
                )
            
            with gr.Row():
                stats_output = gr.Markdown()
        
        with gr.Tab("Model Information"):
            with gr.Row():
                with gr.Column():
                    load_btn = gr.Button("🔄 Load Model", variant="secondary")
                    load_status = gr.Textbox(label="Status", interactive=False)
                    
                with gr.Column():
                    info_btn = gr.Button("📊 Show Model Info", variant="secondary")
                    model_info = gr.Markdown()
        
        # Event handlers
        generate_btn.click(
            fn=generate_text,
            inputs=[prompt_input, temperature, top_k, top_p, max_length],
            outputs=[output_text, stats_output]
        )
        
        load_btn.click(
            fn=load_model,
            outputs=load_status
        )
        
        info_btn.click(
            fn=get_model_info,
            outputs=model_info
        )
        
        # Load model on startup
        demo.load(
            fn=load_model,
            outputs=load_status
        )
    
    return demo

if __name__ == "__main__":
    interface = create_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        debug=True
    )
