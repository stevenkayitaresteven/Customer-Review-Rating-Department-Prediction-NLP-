"""Datasets: synthetic generator, gold set and loaders."""

from .generator import ReviewGenerator, generate_dataset
from .io import load_reviews, save_reviews, split_labels

__all__ = ["ReviewGenerator", "generate_dataset", "load_reviews", "save_reviews", "split_labels"]
