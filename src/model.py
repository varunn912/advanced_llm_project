import torch
import torch.nn as nn
import math
from typing import Optional, Tuple
from .attention import MultiHeadAttention, create_causal_mask

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer models"""
    
    def __init__(self, embedding_dim: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_seq_len, embedding_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * 
                           (-math.log(10000.0) / embedding_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class FeedForwardNetwork(nn.Module):
    """Position-wise feed-forward network with GELU activation"""
    
    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float = 0.1):
        super(FeedForwardNetwork, self).__init__()
        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # More modern activation function
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

class TransformerBlock(nn.Module):
    """Enhanced Transformer block with pre-norm architecture"""
    
    def __init__(self, embedding_dim: int, num_heads: int, hidden_dim: int, 
                 dropout: float = 0.1):
        super(TransformerBlock, self).__init__()
        self.attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForwardNetwork(embedding_dim, hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm architecture (more stable training)
        attn_output = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_output)
        
        ff_output = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_output)
        
        return x

class AdvancedLanguageModel(nn.Module):
    """Enhanced transformer-based language model with modern improvements"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 512, 
                 num_heads: int = 8, num_layers: int = 6, 
                 hidden_dim: int = 2048, max_seq_len: int = 512,
                 dropout: float = 0.1):
        super(AdvancedLanguageModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Token embeddings with proper scaling
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_seq_len, dropout)
        
        # Transformer layers
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layers
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, vocab_size)
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize model parameters with proper scaling"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        # Scale token embeddings
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        
        # Tie input and output embeddings (common practice)
        self.output_projection.weight = self.token_embedding.weight
    
    def forward(self, input_ids: torch.Tensor, 
                return_attention: bool = False) -> torch.Tensor:
        seq_len = input_ids.size(1)
        device = input_ids.device
        
        # Create causal mask
        mask = create_causal_mask(seq_len, device).unsqueeze(0).unsqueeze(0)
        
        # Token embeddings with scaling
        x = self.token_embedding(input_ids) * math.sqrt(self.embedding_dim)
        x = x.transpose(0, 1)  # (seq_len, batch_size, embedding_dim)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Apply transformer blocks
        x = x.transpose(0, 1)  # Back to (batch_size, seq_len, embedding_dim)
        
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask)
        
        # Final layer norm and projection
        x = self.layer_norm(x)
        logits = self.output_projection(x)
        
        return logits
    
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_length: int = 100,
                 temperature: float = 1.0, top_k: int = 50, 
                 top_p: float = 0.9) -> torch.Tensor:
        """Generate text using top-k and top-p sampling"""
        self.eval()
        
        for _ in range(max_length):
            # Forward pass
            logits = self.forward(input_ids)
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                top_k = min(top_k, next_token_logits.size(-1))
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = -float('inf')
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('inf')
            
            # Sample next token
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Check for end-of-sequence
            if input_ids.size(1) >= self.max_seq_len:
                break
        
        return input_ids
