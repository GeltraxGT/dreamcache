"""DreamCache: speculative backend that dreams your next requests."""

from .engine import DreamEngine
from .predictor import Predictor

__all__ = ["DreamEngine", "Predictor"]
__version__ = "0.1.0"
