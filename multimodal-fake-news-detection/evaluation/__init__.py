"""
Evaluation & Metrics Module
"""

from .evaluator import (
    Evaluator,
    evaluate_model,
    compare_models
)

__all__ = [
    'Evaluator',
    'evaluate_model',
    'compare_models'
]
