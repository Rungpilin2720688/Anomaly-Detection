import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

class LLNet(nn.Module):
    """
    LLNet (Low-Light Network) สำหรับปรับความสว่างของภาพ
    ใช้สำหรับแก้ปัญหาภาพมืดในสภาพแวดล้อม low-light
    """
    
    def __init__(self, in_channels=3, out_channels=3, num_features=64):
        super(LLNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_features = num_features
        
        # Encoder - ลดขนาดและเพิ่ม features
        self.encoder = nn.Sequential(
            # Layer 1: 3 -> 32
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Decoder - เพิ่มขนาดและลด features
        self.decoder = nn.Sequential(
            # Layer 1: 256 -> 128
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 2: 128 -> 64
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 64 -> 32
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 4: 32 -> 3 (output)
            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()  # Normalize output to [0, 1]
        )
        
        # Skip connections สำหรับ preserve details
        self.skip1 = nn.Conv2d(32, 32, kernel_size=1)
        self.skip2 = nn.Conv2d(64, 64, kernel_size=1)
        self.skip3 = nn.Conv2d(128, 128, kernel_size=1)
        
        # Global average pooling สำหรับ adaptive enhancement
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Store input for skip connections
        input_x = x
        
        # Encoder path
        enc1 = self.encoder[0:3](x)      # 32 features
        enc2 = self.encoder[3:6](enc1)   # 64 features
        enc3 = self.encoder[6:9](enc2)   # 128 features
        enc4 = self.encoder[9:12](enc3)  # 256 features
        
        # Global context for adaptive enhancement
        global_feat = self.global_pool(enc4).squeeze(-1).squeeze(-1)
        enhancement_factor = self.fc(global_feat)
        
        # Decoder path with skip connections
        dec1 = self.decoder[0:3](enc4)   # 128 features
        dec1 = dec1 + self.skip3(enc3)   # Skip connection
        
        dec2 = self.decoder[3:6](dec1)   # 64 features
        dec2 = dec2 + self.skip2(enc2)   # Skip connection
        
        dec3 = self.decoder[6:9](dec2)   # 32 features
        dec3 = dec3 + self.skip1(enc1)   # Skip connection
        
        output = self.decoder[9:12](dec3)  # 3 features (output)
        
        # Apply adaptive enhancement
        output = output * (1 + enhancement_factor.unsqueeze(-1).unsqueeze(-1))
        
        return output
    
    def enhance_image(self, image, device='cpu'):
        """
        Enhance a single image (numpy array)
        """
        if isinstance(image, np.ndarray):
            # Convert numpy to tensor
            if len(image.shape) == 3:
                image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
            image = torch.from_numpy(image).float().unsqueeze(0)
        
        # Normalize to [0, 1]
        if image.max() > 1.0:
            image = image / 255.0
        
        # Move to device
        image = image.to(device)
        
        # Inference
        self.eval()
        with torch.no_grad():
            enhanced = self.forward(image)
        
        # Convert back to numpy
        enhanced = enhanced.squeeze(0).cpu().numpy()
        if enhanced.shape[0] == 3:
            enhanced = np.transpose(enhanced, (1, 2, 0))  # CHW -> HWC
        
        # Denormalize to [0, 255]
        enhanced = (enhanced * 255).astype(np.uint8)
        
        return enhanced

class LLNetLoss(nn.Module):
    """
    Loss function สำหรับ LLNet
    รวม L1 loss, SSIM loss และ perceptual loss
    """
    
    def __init__(self, alpha=0.7, beta=0.2, gamma=0.1):
        super(LLNetLoss, self).__init__()
        self.alpha = alpha  # Weight for L1 loss
        self.beta = beta    # Weight for SSIM loss
        self.gamma = gamma  # Weight for perceptual loss
        
        self.l1_loss = nn.L1Loss()
    
    def forward(self, pred, target):
        # L1 Loss
        l1 = self.l1_loss(pred, target)
        
        # SSIM Loss (simplified)
        ssim = 1 - self.ssim_loss(pred, target)
        
        # Perceptual Loss (simplified)
        perceptual = self.perceptual_loss(pred, target)
        
        # Total loss
        total_loss = self.alpha * l1 + self.beta * ssim + self.gamma * perceptual
        
        return total_loss
    
    def ssim_loss(self, pred, target, window_size=11):
        """
        Simplified SSIM loss
        """
        # Convert to grayscale for SSIM
        if pred.shape[1] == 3:
            pred_gray = 0.299 * pred[:, 0] + 0.587 * pred[:, 1] + 0.114 * pred[:, 2]
            target_gray = 0.299 * target[:, 0] + 0.587 * target[:, 1] + 0.114 * target[:, 2]
        else:
            pred_gray = pred
            target_gray = target
        
        # Simple SSIM approximation
        mu_pred = F.avg_pool2d(pred_gray, window_size, stride=1, padding=window_size//2)
        mu_target = F.avg_pool2d(target_gray, window_size, stride=1, padding=window_size//2)
        
        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target
        
        sigma_pred_sq = F.avg_pool2d(pred_gray ** 2, window_size, stride=1, padding=window_size//2) - mu_pred_sq
        sigma_target_sq = F.avg_pool2d(target_gray ** 2, window_size, stride=1, padding=window_size//2) - mu_target_sq
        sigma_pred_target = F.avg_pool2d(pred_gray * target_gray, window_size, stride=1, padding=window_size//2) - mu_pred_target
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim = ((2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))
        
        return ssim.mean()
    
    def perceptual_loss(self, pred, target):
        """
        Simplified perceptual loss using VGG features
        """
        # Simple feature extraction
        pred_features = F.avg_pool2d(pred, 8)
        target_features = F.avg_pool2d(target, 8)
        
        return F.mse_loss(pred_features, target_features)

def create_llnet_model(model_type='standard'):
    """
    Factory function สำหรับสร้าง LLNet models ต่างๆ
    """
    if model_type == 'standard':
        return LLNet()
    elif model_type == 'lightweight':
        return LLNet(num_features=32)
    elif model_type == 'heavy':
        return LLNet(num_features=128)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def test_llnet():
    """
    Test function สำหรับทดสอบ LLNet
    """
    print("Testing LLNet...")
    
    # Create model
    model = LLNet()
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
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Test enhancement
    test_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    enhanced = model.enhance_image(test_image)
    print(f"Enhanced image shape: {enhanced.shape}")
    print(f"Enhanced image range: [{enhanced.min()}, {enhanced.max()}]")
    
    print("✅ LLNet test completed successfully!")

if __name__ == "__main__":
    test_llnet() 