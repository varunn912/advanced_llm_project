#!/usr/bin/env python3
"""
Advanced Language Model Training Script
This script trains an enhanced transformer-based language model with modern techniques.
"""

import os
import sys
import torch
from torch.utils.data import random_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import AdvancedLanguageModel
from src.utils import AdvancedTokenizer, TextDataset
from src.trainer import AdvancedTrainer
from configs.model_config import ModelConfig

def main():
    # Configuration
    config = ModelConfig()
    
    print("🚀 Advanced Language Model Training")
    print("=" * 50)
    
    # Load and preprocess data
    print("📚 Loading dataset...")
    with open(config.DATA_PATH, 'r', encoding='utf-8') as f:
        corpus = f.read()
    
    # Create tokenizer
    print("🔤 Building vocabulary...")
    tokenizer = AdvancedTokenizer(vocab_size=config.VOCAB_SIZE or 10000)
    tokenizer.build_vocab(corpus)
    
    # Update config with actual vocab size
    config.VOCAB_SIZE = len(tokenizer.word2idx)
    print(f"Vocabulary size: {config.VOCAB_SIZE:,}")
    
    # Save tokenizer
    os.makedirs('checkpoints', exist_ok=True)
    tokenizer.save('checkpoints/tokenizer.json')
    
    # Create datasets
    print("📦 Creating datasets...")
    sentences = [s.strip() for s in corpus.split('.') if s.strip()]
    dataset = TextDataset(sentences, tokenizer, seq_length=128, stride=64)
    
    # Train/validation split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    
    # Create model
    print("🏗️ Building model...")
    model = AdvancedLanguageModel(
        vocab_size=config.VOCAB_SIZE,
        embedding_dim=config.EMBEDDING_DIM,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        hidden_dim=config.HIDDEN_DIM,
        max_seq_len=config.MAX_SEQ_LEN,
        dropout=config.DROPOUT_RATE
    )
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    
    # Create trainer and start training
    print("🎯 Starting training...")
    trainer = AdvancedTrainer(model, train_dataset, val_dataset, config)
    trainer.train()
    
    print("✅ Training completed!")
    print(f"Best model saved at: {config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
