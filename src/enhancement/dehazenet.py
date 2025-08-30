import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

class DehazeNet(nn.Module):
    """
    DehazeNet สำหรับลบฝนและหมอกออกจากภาพ
    ใช้สำหรับแก้ปัญหาภาพที่มีฝน, หมอก, ความชื้น
    """
    
    def __init__(self, in_channels=3, out_channels=3, num_features=64):
        super(DehazeNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_features = num_features
        
        # Feature extraction layers
        self.feature_extraction = nn.Sequential(
            # Layer 1: 3 -> 64
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 2: 64 -> 64
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 64 -> 64
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Rain streak removal
        self.rain_removal = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Haze removal
        self.haze_removal = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Reconstruction layers
        self.reconstruction = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()  # Output range [-1, 1]
        )
        
        # Attention mechanism สำหรับ focus บน areas ที่มีฝน/หมอก
        self.attention = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Global context สำหรับ adaptive dehazing
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Feature extraction
        features = self.feature_extraction(x)
        
        # Rain removal
        rain_removed = self.rain_removal(features)
        
        # Haze removal
        haze_removed = self.haze_removal(rain_removed)
        
        # Attention mechanism
        attention_map = self.attention(haze_removed)
        
        # Apply attention
        attended_features = haze_removed * attention_map
        
        # Global context
        global_feat = self.global_pool(attended_features).squeeze(-1).squeeze(-1)
        global_weight = self.global_fc(global_feat)
        
        # Reconstruction with global context
        output = self.reconstruction(attended_features)
        
        # Apply global weight
        output = output * (1 + global_weight.unsqueeze(-1).unsqueeze(-1))
        
        return output
    
    def dehaze_image(self, image, device='cpu'):
        """
        Dehaze a single image (numpy array)
        """
        if isinstance(image, np.ndarray):
            # Convert numpy to tensor
            if len(image.shape) == 3:
                image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
            image = torch.from_numpy(image).float().unsqueeze(0)
        
        # Normalize to [-1, 1] for Tanh output
        if image.max() > 1.0:
            image = (image / 255.0) * 2 - 1
        
        # Move to device
        image = image.to(device)
        
        # Inference
        self.eval()
        with torch.no_grad():
            dehazed = self.forward(image)
        
        # Convert back to numpy
        dehazed = dehazed.squeeze(0).cpu().numpy()
        if dehazed.shape[0] == 3:
            dehazed = np.transpose(dehazed, (1, 2, 0))  # CHW -> HWC
        
        # Denormalize to [0, 255]
        dehazed = ((dehazed + 1) / 2 * 255).astype(np.uint8)
        
        return dehazed
    
    def add_rain_effect(self, image, intensity=0.5):
        """
        Add synthetic rain effect for training data augmentation
        """
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            
            # Create rain streaks
            rain = np.zeros((h, w), dtype=np.uint8)
            
            # Random rain streaks
            num_streaks = int(intensity * 100)
            for _ in range(num_streaks):
                x = np.random.randint(0, w)
                y = np.random.randint(0, h)
                length = np.random.randint(10, 30)
                angle = np.random.uniform(-np.pi/6, np.pi/6)
                
                # Draw rain streak
                end_x = int(x + length * np.cos(angle))
                end_y = int(y + length * np.sin(angle))
                
                if 0 <= end_x < w and 0 <= end_y < h:
                    cv2.line(rain, (x, y), (end_x, end_y), 255, 1)
            
            # Apply rain effect
            rain_effect = cv2.GaussianBlur(rain, (3, 3), 0)
            rain_effect = rain_effect.astype(np.float32) / 255.0
            
            # Blend with original image
            rainy_image = image.astype(np.float32)
            for c in range(3):
                rainy_image[:, :, c] = rainy_image[:, :, c] * (1 - rain_effect * 0.3)
            
            return rainy_image.astype(np.uint8)
        
        return image
    
    def add_haze_effect(self, image, thickness=0.4):
        """
        Add synthetic haze effect for training data augmentation
        """
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            
            # Create haze mask
            haze = np.ones((h, w), dtype=np.float32) * thickness
            
            # Add some variation
            noise = np.random.normal(0, 0.1, (h, w))
            haze = np.clip(haze + noise, 0, 1)
            
            # Apply haze effect
            hazy_image = image.astype(np.float32)
            for c in range(3):
                hazy_image[:, :, c] = hazy_image[:, :, c] * (1 - haze) + 255 * haze * 0.8
            
            return hazy_image.astype(np.uint8)
        
        return image

class DehazeNetLoss(nn.Module):
    """
    Loss function สำหรับ DehazeNet
    รวม L1 loss, perceptual loss และ adversarial loss
    """
    
    def __init__(self, alpha=0.6, beta=0.3, gamma=0.1):
        super(DehazeNetLoss, self).__init__()
        self.alpha = alpha  # Weight for L1 loss
        self.beta = beta    # Weight for perceptual loss
        self.gamma = gamma  # Weight for adversarial loss
        
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, target):
        # L1 Loss
        l1 = self.l1_loss(pred, target)
        
        # Perceptual Loss (simplified)
        perceptual = self.perceptual_loss(pred, target)
        
        # Adversarial Loss (simplified)
        adversarial = self.adversarial_loss(pred, target)
        
        # Total loss
        total_loss = self.alpha * l1 + self.beta * perceptual + self.gamma * adversarial
        
        return total_loss
    
    def perceptual_loss(self, pred, target):
        """
        Simplified perceptual loss
        """
        # Extract features using average pooling
        pred_features = F.avg_pool2d(pred, 4)
        target_features = F.avg_pool2d(target, 4)
        
        return F.mse_loss(pred_features, target_features)
    
    def adversarial_loss(self, pred, target):
        """
        Simplified adversarial loss
        """
        # Simple discriminator loss approximation
        return F.mse_loss(pred, target)

def create_dehazenet_model(model_type='standard'):
    """
    Factory function สำหรับสร้าง DehazeNet models ต่างๆ
    """
    if model_type == 'standard':
        return DehazeNet()
    elif model_type == 'lightweight':
        return DehazeNet(num_features=32)
    elif model_type == 'heavy':
        return DehazeNet(num_features=128)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def test_dehazenet():
    """
    Test function สำหรับทดสอบ DehazeNet
    """
    print("Testing DehazeNet...")
    
    # Create model
    model = DehazeNet()
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test input
    batch_size = 2
    channels = 3
    height = 158
    width = 238
    
    x = torch.randn(batch_size, channels, height, width)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model.forward(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Test dehazing
    test_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    dehazed = model.dehaze_image(test_image)
    print(f"Dehazed image shape: {dehazed.shape}")
    print(f"Dehazed image range: [{dehazed.min()}, {dehazed.max()}]")
    
    # Test rain effect
    rainy_image = model.add_rain_effect(test_image, intensity=0.5)
    print(f"Rainy image shape: {rainy_image.shape}")
    
    # Test haze effect
    hazy_image = model.add_haze_effect(test_image, thickness=0.4)
    print(f"Hazy image shape: {hazy_image.shape}")
    
    print("✅ DehazeNet test completed successfully!")

if __name__ == "__main__":
    test_dehazenet() 