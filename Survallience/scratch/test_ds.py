import os
import sys

# Add root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_lstm import ActivityDataset
import torch

def test():
    print("Testing Dataset...")
    train_root = os.path.join('Data', 'Train')
    if not os.path.exists(train_root):
        print("Data/Train not found")
        return
        
    # Just check if it can initialize and find classes
    ds = ActivityDataset(train_root, seq_length=10, step=1000) # Large step to make it fast
    print(f"Dataset len: {len(ds)}")
    
    if len(ds) > 0:
        frames, label = ds[0]
        print(f"Frame shape: {frames.shape}")
        print(f"Label: {label}")
        
    print(f"CUDA: {torch.cuda.is_available()}")

if __name__ == "__main__":
    test()
