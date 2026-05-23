import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, inputs, targets):
        # Line 1: Cross entropy per sample (don't average yet)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Line 2: Get probability of correct class
        pt = torch.exp(-ce_loss)
        
        # Line 3: Apply focal weight
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        # Line 4: Average over batch
        return focal_loss.mean()
