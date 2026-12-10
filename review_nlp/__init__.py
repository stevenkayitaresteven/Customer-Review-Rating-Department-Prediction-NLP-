"""Customer review NLP: text-derived rating, department routing, feedback
type and issue extraction.

Quick start::

    from review_nlp import ReviewAnalyzer
    model = ReviewAnalyzer.load("models/review_analyzer.joblib")
    model.analyze("The product is excellent, but delivery was late.")
"""

__version__ = "1.0.0"

from .models import ReviewAnalyzer  # noqa: E402

__all__ = ["ReviewAnalyzer", "__version__"]
