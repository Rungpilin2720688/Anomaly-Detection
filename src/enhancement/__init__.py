"""
Enhanced Anomaly Detection Enhancement Module

This module contains enhancement models for improving video quality:
- LLNet: Low-light enhancement
- DehazeNet: Rain/haze removal
- FSRNet: Super resolution
"""

from .llnet import LLNet, LLNetLoss, create_llnet_model
from .dehazenet import DehazeNet, DehazeNetLoss, create_dehazenet_model
from .fsrnet import FSRNet, FSRNetLoss, create_fsrnet_model

__all__ = [
    'LLNet',
    'LLNetLoss', 
    'create_llnet_model',
    'DehazeNet',
    'DehazeNetLoss',
    'create_dehazenet_model',
    'FSRNet',
    'FSRNetLoss',
    'create_fsrnet_model'
]

__version__ = '1.0.0'
__author__ = 'Enhanced Anomaly Detection Team' 