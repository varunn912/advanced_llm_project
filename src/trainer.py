import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from typing import Optional

class AdvancedTrainer:
    """Enhanced training system with modern techniques"""
    
    def __init__(self, model, train_dataset, val_dataset, config):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device
        self.model.to(self.device)
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
            betas=(0.9, 0.95)
        )
        
        # Learning rate scheduler with warmup
        self.scheduler = self._create_scheduler()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
        
        # Gradient scaler for mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
        
        # Logging
        self.writer = SummaryWriter(config.LOG_DIR)
        
        # Create directories
        os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
        os.makedirs(config.LOG_DIR, exist_ok=True)
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _create_scheduler(self):
        """Create learning rate scheduler with warmup"""
        def lr_lambda(step):
            if step < self.config.WARMUP_STEPS:
                return step / self.config.WARMUP_STEPS
            else:
                progress = (step - self.config.WARMUP_STEPS) / (len(self.train_loader) * self.config.NUM_EPOCHS - self.config.WARMUP_STEPS)
                return 0.5 * (1 + math.cos(math.pi * progress))
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS}')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward pass with mixed precision
            if self.scaler:
                with torch.cuda.amp.autocast():
                    logits = self.model(inputs)
                    loss = self.criterion(logits.reshape(-1, logits.size(-1)), 
                                        targets.reshape(-1))
            else:
                logits = self.model(inputs)
                loss = self.criterion(logits.reshape(-1, logits.size(-1)), 
                                    targets.reshape(-1))
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP)
                self.optimizer.step()
            
            self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            if self.global_step % 10 == 0:
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/LR', self.scheduler.get_last_lr()[0], self.global_step)
            
            # Update progress bar
            avg_loss = total_loss / num_batches
            pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'})
        
        return total_loss / num_batches
    
    def evaluate(self):
        """Evaluate on validation set"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                if self.scaler:
                    with torch.cuda.amp.autocast():
                        logits = self.model(inputs)
                        loss = self.criterion(logits.reshape(-1, logits.size(-1)), 
                                            targets.reshape(-1))
                else:
                    logits = self.model(inputs)
                    loss = self.criterion(logits.reshape(-1, logits.size(-1)), 
                                        targets.reshape(-1))
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = math.exp(avg_loss)
        
        return avg_loss, perplexity
    
    def train(self):
        """Main training loop"""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.config.NUM_EPOCHS):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Evaluate
            if (epoch + 1) % self.config.EVAL_INTERVAL == 0:
                val_loss, perplexity = self.evaluate()
                
                print(f'\nEpoch {epoch+1}/{self.config.NUM_EPOCHS}:')
                print(f'  Train Loss: {train_loss:.4f}')
                print(f'  Val Loss: {val_loss:.4f}')
                print(f'  Perplexity: {perplexity:.4f}')
                
                # Log validation metrics
                self.writer.add_scalar('Val/Loss', val_loss, self.global_step)
                self.writer.add_scalar('Val/Perplexity', perplexity, self.global_step)
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_model('best_model.pth')
                    print(f'  New best model saved! (Val Loss: {val_loss:.4f})')
            
            # Save checkpoint
            if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_checkpoint(epoch, train_loss)
        
        # Save final model
        self.save_model()
        self.writer.close()
        print("Training completed!")
    
    def save_model(self, filename=None):
        """Save model state"""
        if filename is None:
            filename = self.config.MODEL_SAVE_PATH
        else:
            filename = os.path.join(os.path.dirname(self.config.MODEL_SAVE_PATH), filename)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config.__dict__ if hasattr(self.config, '__dict__') else self.config,
        }, filename)
    
    def save_checkpoint(self, epoch, loss):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
        }
        
        checkpoint_path = os.path.join(os.path.dirname(self.config.MODEL_SAVE_PATH), f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, checkpoint_path)
