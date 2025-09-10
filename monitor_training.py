# monitor_training.py - Run this in a separate terminal
import os
import time
import matplotlib.pyplot as plt

def monitor_checkpoints():
    """Monitor checkpoint directory for progress updates"""
    checkpoint_dir = "checkpoints"
    log_dir = "logs"
    
    print("🔍 Training Monitor Started")
    print("=" * 50)
    
    while True:
        # Check for checkpoint files
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
            print(f"📁 Checkpoints found: {len(checkpoints)}")
            
            for checkpoint in sorted(checkpoints)[-3:]:  # Show last 3
                size = os.path.getsize(os.path.join(checkpoint_dir, checkpoint))
                print(f"   📄 {checkpoint} ({size//1024}KB)")
        
        # Check for log files
        if os.path.exists(log_dir):
            log_files = os.listdir(log_dir)
            if log_files:
                print(f"📊 Log files: {len(log_files)} active")
        
        print(f"🕐 {time.strftime('%H:%M:%S')} - Training still active...")
        print("-" * 30)
        time.sleep(60)  # Check every minute

if __name__ == "__main__":
    monitor_checkpoints()
