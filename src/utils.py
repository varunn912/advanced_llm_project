import torch
import re
import pickle
from typing import Dict, List, Tuple, Optional
from collections import Counter
import json

class AdvancedTokenizer:
    """Advanced tokenizer with subword capabilities"""
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.word_freqs = Counter()
        
        # Special tokens
        self.special_tokens = {
            '<pad>': 0,
            '<unk>': 1,
            '<bos>': 2,
            '<eos>': 3
        }
        
        for token, idx in self.special_tokens.items():
            self.word2idx[token] = idx
            self.idx2word[idx] = token
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        
        # Add spaces around punctuation
        text = re.sub(r'([.,!?;:])', r' \1 ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def build_vocab(self, corpus: str):
        """Build vocabulary from corpus with BPE-inspired approach"""
        # Preprocess text
        corpus = self.preprocess_text(corpus)
        
        # Count word frequencies
        words = corpus.split()
        self.word_freqs = Counter(words)
        
        # Get most frequent words
        most_common_words = self.word_freqs.most_common(self.vocab_size - len(self.special_tokens))
        
        # Build vocabulary
        current_idx = len(self.special_tokens)
        for word, _ in most_common_words:
            if word not in self.word2idx:
                self.word2idx[word] = current_idx
                self.idx2word[current_idx] = word
                current_idx += 1
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        text = self.preprocess_text(text)
        words = text.split()
        
        # Add BOS token
        token_ids = [self.special_tokens['<bos>']]
        
        for word in words:
            if word in self.word2idx:
                token_ids.append(self.word2idx[word])
            else:
                token_ids.append(self.special_tokens['<unk>'])
        
        # Add EOS token
        token_ids.append(self.special_tokens['<eos>'])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text"""
        words = []
        for token_id in token_ids:
            if token_id in self.idx2word:
                word = self.idx2word[token_id]
                if word not in ['<pad>', '<bos>', '<eos>']:
                    words.append(word)
        
        return ' '.join(words)
    
    def save(self, filepath: str):
        """Save tokenizer to file"""
        tokenizer_data = {
            'vocab_size': self.vocab_size,
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'word_freqs': dict(self.word_freqs),
            'special_tokens': self.special_tokens
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
    
    def load(self, filepath: str):
        """Load tokenizer from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            tokenizer_data = json.load(f)
        
        self.vocab_size = tokenizer_data['vocab_size']
        self.word2idx = tokenizer_data['word2idx']
        self.idx2word = {int(k): v for k, v in tokenizer_data['idx2word'].items()}
        self.word_freqs = Counter(tokenizer_data['word_freqs'])
        self.special_tokens = tokenizer_data['special_tokens']

class TextDataset:
    """Enhanced dataset class with sliding window approach"""
    
    def __init__(self, texts: List[str], tokenizer: AdvancedTokenizer, 
                 seq_length: int = 128, stride: int = 64):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.stride = stride
        
        # Tokenize all texts
        self.token_sequences = []
        for text in texts:
            tokens = tokenizer.encode(text)
            self.token_sequences.extend(tokens)
        
        # Create sliding windows
        self.examples = []
        for i in range(0, len(self.token_sequences) - seq_length, stride):
            self.examples.append(self.token_sequences[i:i + seq_length + 1])
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        sequence = self.examples[idx]
        return torch.tensor(sequence[:-1]), torch.tensor(sequence[1:])

def calculate_perplexity(model, dataloader, device):
    """Calculate perplexity on a dataset"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), 
                targets.reshape(-1), 
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += targets.numel()
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss))
    
    return perplexity.item()

def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)

def load_checkpoint(filepath, model, optimizer=None):
    """Load training checkpoint"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['loss']
