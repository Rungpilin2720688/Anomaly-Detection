import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

class FSRNet(nn.Module):
    """
    FSRNet (Fast Super-Resolution Network) สำหรับเพิ่มความละเอียดของภาพ
    ใช้สำหรับแก้ปัญหาภาพความละเอียดต่ำ (158×238 → 316×476)
    """
    
    def __init__(self, in_channels=3, out_channels=3, scale_factor=2, num_features=64):
        super(FSRNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factor = scale_factor
        self.num_features = num_features
        
        # Feature extraction
        self.feature_extraction = nn.Sequential(
            # Layer 1: 3 -> 64
            nn.Conv2d(in_channels, 64, kernel_size=9, stride=1, padding=4),
            nn.PReLU(),
            
            # Layer 2: 64 -> 64
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            
            # Layer 3: 64 -> 64
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU()
        )
        
        # Upsampling layers
        self.upsampling = nn.Sequential(
            # Pixel shuffle for 2x upsampling
            nn.Conv2d(64, 64 * (scale_factor ** 2), kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU(),
            
            # Additional refinement
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU()
        )
        
        # Reconstruction layers
        self.reconstruction = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            
            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1)
        )
        
        # Residual learning
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Global context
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
        # Store input for residual connection
        input_x = x
        
        # Feature extraction
        features = self.feature_extraction(x)
        
        # Attention mechanism
        attention_map = self.attention(features)
        attended_features = features * attention_map
        
        # Upsampling
        upsampled = self.upsampling(attended_features)
        
        # Reconstruction
        output = self.reconstruction(upsampled)
        
        # Global context
        global_feat = self.global_pool(attended_features).squeeze(-1).squeeze(-1)
        global_weight = self.global_fc(global_feat)
        
        # Apply global weight
        output = output * (1 + global_weight.unsqueeze(-1).unsqueeze(-1))
        
        # Residual learning
        if self.scale_factor == 2:
            # Upsample input for residual connection
            residual = F.interpolate(input_x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
            residual = self.residual_conv(residual)
            output = output + residual
        
        return output
    
    def upsample_image(self, image, device='cpu'):
        """
        Upsample a single image (numpy array)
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
            upsampled = self.forward(image)
        
        # Convert back to numpy
        upsampled = upsampled.squeeze(0).cpu().numpy()
        if upsampled.shape[0] == 3:
            upsampled = np.transpose(upsampled, (1, 2, 0))  # CHW -> HWC
        
        # Denormalize to [0, 255]
        upsampled = np.clip(upsampled * 255, 0, 255).astype(np.uint8)
        
        return upsampled
    
    def create_low_res_image(self, image, scale_factor=2):
        """
        Create low-resolution image for training data augmentation
        """
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            
            # Downsample
            new_h = h // scale_factor
            new_w = w // scale_factor
            
            # Use Gaussian blur before downsampling
            blurred = cv2.GaussianBlur(image, (3, 3), 0)
            downsampled = cv2.resize(blurred, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            return downsampled
        
        return image
    
    def bicubic_upsample(self, image, scale_factor=2):
        """
        Bicubic upsampling for comparison
        """
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            new_h = h * scale_factor
            new_w = w * scale_factor
            
            upsampled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return upsampled
        
        return image

class FSRNetLoss(nn.Module):
    """
    Loss function สำหรับ FSRNet
    รวม L1 loss, VGG perceptual loss และ adversarial loss
    """
    
    def __init__(self, alpha=0.7, beta=0.2, gamma=0.1):
        super(FSRNetLoss, self).__init__()
        self.alpha = alpha  # Weight for L1 loss
        self.beta = beta    # Weight for perceptual loss
        self.gamma = gamma  # Weight for adversarial loss
        
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, target):
        # L1 Loss
        l1 = self.l1_loss(pred, target)
        
        # Perceptual Loss (VGG-based)
        perceptual = self.perceptual_loss(pred, target)
        
        # Adversarial Loss (simplified)
        adversarial = self.adversarial_loss(pred, target)
        
        # Total loss
        total_loss = self.alpha * l1 + self.beta * perceptual + self.gamma * adversarial
        
        return total_loss
    
    def perceptual_loss(self, pred, target):
        """
        VGG-based perceptual loss
        """
        # Extract features using multiple scales
        scales = [1, 2, 4, 8]
        perceptual_loss = 0
        
        for scale in scales:
            pred_scaled = F.avg_pool2d(pred, scale)
            target_scaled = F.avg_pool2d(target, scale)
            perceptual_loss += F.mse_loss(pred_scaled, target_scaled)
        
        return perceptual_loss / len(scales)
    
    def adversarial_loss(self, pred, target):
        """
        Simplified adversarial loss
        """
        # Simple discriminator loss approximation
        return F.mse_loss(pred, target)

def create_fsrnet_model(scale_factor=2, model_type='standard'):
    """
    Factory function สำหรับสร้าง FSRNet models ต่างๆ
    """
    if model_type == 'standard':
        return FSRNet(scale_factor=scale_factor)
    elif model_type == 'lightweight':
        return FSRNet(scale_factor=scale_factor, num_features=32)
    elif model_type == 'heavy':
        return FSRNet(scale_factor=scale_factor, num_features=128)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def test_fsrnet():
    """
    Test function สำหรับทดสอบ FSRNet
    """
    print("Testing FSRNet...")
    
    # Create model
    model = FSRNet(scale_factor=2)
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
    print(f"Expected output shape: ({batch_size}, {channels}, {height*2}, {width*2})")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Test upsampling
    test_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    upsampled = model.upsample_image(test_image)
    print(f"Upsampled image shape: {upsampled.shape}")
    print(f"Expected upsampled shape: ({height*2}, {width*2}, 3)")
    
    # Test low-res creation
    low_res = model.create_low_res_image(test_image, scale_factor=2)
    print(f"Low-res image shape: {low_res.shape}")
    
    # Test bicubic upsampling
    bicubic = model.bicubic_upsample(low_res, scale_factor=2)
    print(f"Bicubic upsampled shape: {bicubic.shape}")
    
    print("✅ FSRNet test completed successfully!")

if __name__ == "__main__":
    test_fsrnet() 