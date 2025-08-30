import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import argparse
import os
from model import ConvAutoencoder
from data_utils import load_ucsd_frames

def load_avenue_frames(data_dir, max_frames_per_video=100, resize=(128, 128)):
    """
    โหลด Avenue dataset frames
    """
    import cv2
    from pathlib import Path
    
    frames = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"Data directory not found: {data_dir}")
        return np.array([])
    
    # Load training video frames from subfolders in data_path
    for video_dir in data_path.iterdir():
        if video_dir.is_dir():
            print(f"Loading {video_dir.name}...")
            video_frames = []
            for frame_file in sorted(video_dir.glob("*.jpg")):
                frame = cv2.imread(str(frame_file))
                if frame is not None:
                    frame = cv2.resize(frame, resize)
                    video_frames.append(frame)
                    if len(video_frames) >= max_frames_per_video:
                        break
            frames.extend(video_frames)
            print(f"Loaded {len(video_frames)} frames from {video_dir.name}")
    return np.array(frames)

def main():
    parser = argparse.ArgumentParser(description='Train autoencoder for anomaly detection')
    parser.add_argument('--dataset', type=str, default='ucsd', 
                       choices=['ucsd', 'avenue'], help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default=None, help='Custom data directory')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--max_frames', type=int, default=50, help='Max frames per video')
    
    args = parser.parse_args()
    
    # Config
    if args.data_dir:
        DATA_DIR = args.data_dir
    elif args.dataset == 'avenue':
        DATA_DIR = '/Users/rungpilinanantathanavit/Documents/Avenue_Dataset/train'
    else:
        DATA_DIR = 'data/frames_train'  # UCSD dataset
    
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LR = args.lr
    MAX_FRAMES = args.max_frames
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Dataset: {args.dataset}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Using device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LR}")
    print(f"Max frames per video: {MAX_FRAMES}")
    
    # Load data
    print(f"\nLoading {args.dataset} training data...")
    
    if args.dataset == 'avenue':
        frames = load_avenue_frames(
            DATA_DIR,
            max_frames_per_video=MAX_FRAMES,
            resize=(128, 128)
        )
    else:
        frames = load_ucsd_frames(
            DATA_DIR, 
            video_indices=[0, 1, 2],  # ใช้ 3 วิดีโอแรก
            max_frames_per_video=MAX_FRAMES,
            resize=(128, 128)
        )
    
    if len(frames) == 0:
        print("❌ No frames loaded. Please check your data directory.")
        return
    
    print(f"Loaded {len(frames)} frames with shape {frames.shape}")
    
    # Preprocess data
    frames = frames.astype(np.float32) / 255.0
    frames = np.transpose(frames, (0, 3, 1, 2))  # (N, C, H, W)
    dataset = TensorDataset(torch.tensor(frames))
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Model
    model = ConvAutoencoder().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\nStarting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            x = batch[0].to(DEVICE)
            out = model(x)
            loss = criterion(out, x)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{EPOCHS}, Average Loss: {avg_loss:.6f}")
    
    # Save model
    model_filename = f'autoencoder_{args.dataset}.pth'
    torch.save(model.state_dict(), model_filename)
    print(f'Model saved to {model_filename}')

if __name__ == "__main__":
    main() 