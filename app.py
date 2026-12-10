"""Web demo launcher: ``python app.py`` then open http://127.0.0.1:7860.

Same as ``review-nlp demo``; also works as the entry point of a Hugging Face Space.
Options: ``--model PATH``, ``--host 0.0.0.0``, ``--port 7860``, ``--share``.
"""

from review_nlp.demo import main

if __name__ == "__main__":
    main()
