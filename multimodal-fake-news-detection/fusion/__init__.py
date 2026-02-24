"""
Multimodal Fusion Module
"""

from .multimodal_fusion import (
    MultimodalFusion,
    ConcatenationFusion,
    AttentionFusion,
    EarlyFusion,
    LateFusion,
    GatedFusion,
    MultimodalClassifier,
    get_fusion_module
)

__all__ = [
    'MultimodalFusion',
    'ConcatenationFusion',
    'AttentionFusion',
    'EarlyFusion',
    'LateFusion',
    'GatedFusion',
    'MultimodalClassifier',
    'get_fusion_module'
]
