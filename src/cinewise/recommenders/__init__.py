"""Recommendation models for CINEWISE."""

from .content import ContentBasedRecommender
from .hybrid import HybridRecommender
from .item_cf import ItemCFRecommender
from .popularity import PopularityRecommender
from .svd import TruncatedSVDRecommender

__all__ = [
    "PopularityRecommender",
    "ContentBasedRecommender",
    "ItemCFRecommender",
    "TruncatedSVDRecommender",
    "HybridRecommender",
]
