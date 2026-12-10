"""A small, self-contained lexicon-based sentiment analyser.

The scoring rules follow VADER (Hutto & Gilbert, 2014): word valences on a
-4..+4 scale, boosters and dampeners ("very", "slightly"), negation flipping,
the "but" rule (the clause after "but" dominates), exclamation emphasis, and a
compound score squashed into [-1, 1]. The lexicon is tuned to the customer
service domain: "late", "on hold", "took forever", "hidden fees" and
"stopped working" carry sentiment here even though general-purpose lexicons
often treat them as neutral.

It is used three ways:

* as dense features for the rating and feedback-type classifiers,
* to score each clause of a review (aspect-level sentiment), and
* to pick the primary department (the one customers are least happy with).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .preprocessing import NEGATIONS, expand_contractions, normalize, split_clauses, tokenize

# fmt: off
WORD_VALENCE: dict[str, float] = {
    # --- positive -----------------------------------------------------------
    "good": 1.9, "great": 3.1, "excellent": 3.2, "amazing": 2.8, "awesome": 3.1, "fantastic": 2.6,
    "perfect": 2.7, "perfectly": 2.7, "love": 3.2, "loved": 2.9, "loves": 2.7, "loving": 2.9,
    "liked": 1.8, "nice": 1.8, "happy": 2.7, "pleased": 1.9, "satisfied": 1.8, "glad": 2.0,
    "recommend": 1.5, "recommended": 1.5, "fast": 1.3, "quick": 1.1, "quickly": 1.1, "speedy": 1.5,
    "prompt": 1.3, "promptly": 1.3, "early": 0.9, "helpful": 1.9, "friendly": 2.2, "polite": 1.8,
    "professional": 1.6, "courteous": 1.8, "kind": 2.0, "easy": 1.9, "easily": 1.4, "smooth": 1.5,
    "smoothly": 1.5, "seamless": 1.8, "simple": 0.8, "convenient": 1.6, "reliable": 1.8,
    "sturdy": 1.5, "durable": 1.6, "solid": 1.2, "comfortable": 1.8, "beautiful": 2.9,
    "gorgeous": 3.0, "lovely": 2.8, "outstanding": 3.0, "superb": 3.1, "brilliant": 2.8,
    "wonderful": 2.7, "impressive": 2.3, "impressed": 2.1, "delighted": 2.9, "thrilled": 2.8,
    "enjoy": 2.2, "enjoyed": 2.3, "worth": 1.3, "fair": 1.3, "affordable": 1.2, "accurate": 1.2,
    "secure": 1.2, "safe": 1.5, "safely": 1.2, "intact": 1.3, "resolved": 1.5, "solved": 1.6,
    "fixed": 1.0, "thanks": 1.9, "thank": 1.5, "appreciate": 1.7, "appreciated": 1.8,
    "best": 3.2, "better": 1.9, "decent": 1.0, "fine": 0.8, "okay": 0.9, "ok": 0.9,
    "flawless": 2.8, "flawlessly": 2.8, "responsive": 1.5, "efficient": 1.8, "efficiently": 1.6,
    "generous": 2.3, "excited": 1.8, "exceeded": 2.0, "pleasant": 2.2, "superfast": 2.0,
    "intuitive": 1.8, "patient": 1.5, "knowledgeable": 1.6, "quality": 0.4, "recommendable": 1.6,
    "terrific": 2.9, "fabulous": 2.9, "stunning": 2.6, "joy": 2.6, "pleasure": 2.2,
    "transparent": 1.2, "painless": 1.6, "effortless": 1.8, "attentive": 1.7, "genuine": 1.2,
    # --- negative -----------------------------------------------------------
    "bad": -2.5, "terrible": -2.5, "awful": -2.3, "horrible": -2.5, "horrendous": -2.8,
    "worst": -3.1, "poor": -2.1, "poorly": -1.9, "disappointed": -1.9, "disappointing": -2.2,
    "disappointment": -2.3, "hate": -2.7, "hated": -3.0, "useless": -1.8, "broken": -1.6,
    "broke": -1.4, "damaged": -1.9, "dented": -1.4, "crushed": -1.6, "torn": -1.4,
    "defective": -2.0, "faulty": -2.0, "flimsy": -1.6, "cheaply": -1.5, "late": -1.5,
    "delayed": -1.5, "delay": -1.3, "delays": -1.3, "slow": -1.6, "slowly": -1.3,
    "lost": -1.3, "missing": -1.2, "wrong": -2.1, "rude": -2.3, "dismissive": -1.8,
    "unprofessional": -2.1, "unhelpful": -2.1, "incompetent": -2.4, "ignored": -1.6,
    "ignore": -1.4, "frustrating": -2.2, "frustrated": -2.0, "annoying": -1.8, "annoyed": -1.7,
    "angry": -2.3, "furious": -2.8, "upset": -1.6, "unacceptable": -2.5, "ridiculous": -1.9,
    "nightmare": -2.4, "scam": -2.5, "waste": -1.8, "wasted": -1.6, "avoid": -1.6,
    "refused": -1.6, "refuse": -1.4, "denied": -1.4, "rejected": -1.6, "declined": -1.2,
    "failed": -2.0, "fails": -1.8, "fail": -2.0, "failure": -2.1, "failing": -1.9,
    "error": -1.4, "errors": -1.4, "crash": -1.7, "crashed": -1.8, "crashes": -1.8,
    "crashing": -1.8, "freezes": -1.5, "froze": -1.4, "frozen": -1.0, "glitchy": -1.6,
    "buggy": -1.8, "bug": -1.2, "bugs": -1.2, "glitch": -1.2, "issue": -0.8, "issues": -0.8,
    "problem": -1.2, "problems": -1.2, "complicated": -1.3, "confusing": -1.6, "hassle": -1.5,
    "difficult": -1.5, "impossible": -1.8, "overcharged": -2.2, "overpriced": -1.7,
    "expensive": -1.0, "misleading": -2.0, "inaccurate": -1.5, "uncomfortable": -1.7,
    "unfortunately": -1.5, "sadly": -1.4, "regret": -2.0, "mess": -1.5, "sloppy": -1.7,
    "cheap": -0.4, "stolen": -2.0, "unreliable": -1.9, "unresponsive": -1.9, "careless": -1.8,
    "worse": -2.1, "mediocre": -1.3, "meh": -0.8, "shoddy": -2.0, "pathetic": -2.5,
    "disgusting": -2.6, "appalling": -2.7, "dreadful": -2.5, "lousy": -2.2, "flaky": -1.4,
    "condescending": -2.0, "arrogant": -2.0, "clueless": -1.7, "incorrect": -1.5,
    "malfunctioning": -2.0, "malfunctioned": -2.0, "malfunctions": -2.0, "leaking": -1.4,
    "leaks": -1.4, "ripped": -1.6, "scratched": -1.3, "shattered": -1.8, "cracked": -1.5,
    "complaint": -1.0, "complain": -1.2, "overdue": -1.5, "endless": -0.8, "awkward": -1.2,
    "smaller": -0.3, "unusable": -2.2, "laggy": -1.5, "stuck": -1.2, "rubbish": -2.2,
    "garbage": -2.3, "junk": -2.2, "fraud": -2.8, "fraudulent": -2.8, "unclear": -1.0,
    "wait": -0.4, "waited": -0.8, "waiting": -0.6, "ages": -0.6,
    "comfy": 1.8, "cozy": 1.8, "breeze": 1.6, "spacious": 1.5, "stylish": 1.8, "sneaky": -1.8,
    "disgraceful": -2.6, "unanswered": -1.5, "smashed": -2.0, "soaked": -1.4, "fraying": -1.4,
    "frayed": -1.4, "snapped": -1.6, "wiped": -0.8, "hacked": -2.0, "threatened": -1.4,
    "liar": -2.0, "snarky": -1.8, "squashed": -1.2, "dead": -1.5, "gripe": -1.0, "downside": -1.0,
}

PHRASE_VALENCE: dict[tuple[str, ...], float] = {
    ("took", "forever"): -2.0, ("takes", "forever"): -2.0, ("take", "forever"): -2.0,
    ("taking", "forever"): -2.0, ("fell", "apart"): -2.2, ("falling", "apart"): -2.2,
    ("falls", "apart"): -2.2, ("stopped", "working"): -2.2, ("stops", "working"): -2.2,
    ("not", "working"): -1.8, ("does", "not", "work"): -2.0, ("did", "not", "work"): -2.0,
    ("never", "arrived"): -2.3, ("never", "came"): -2.0, ("never", "received"): -2.3,
    ("never", "showed", "up"): -2.3, ("hung", "up"): -1.8, ("on", "hold"): -1.0,
    ("waste", "of", "money"): -2.6, ("waste", "of", "time"): -2.3, ("highly", "recommend"): 2.8,
    ("highly", "recommended"): 2.8, ("on", "time"): 1.2, ("ahead", "of", "schedule"): 1.6,
    ("well", "packaged"): 1.5, ("well", "packed"): 1.5, ("well", "made"): 1.8,
    ("well", "built"): 1.8, ("hassle", "free"): 2.0, ("no", "problems"): 1.5,
    ("no", "problem"): 1.3, ("no", "issues"): 1.5, ("no", "complaints"): 1.6,
    ("hidden", "fees"): -2.0, ("hidden", "charges"): -2.0, ("hidden", "costs"): -2.0,
    ("still", "waiting"): -1.6, ("not", "received"): -1.8, ("not", "arrived"): -1.8,
    ("never", "again"): -2.0, ("do", "not", "buy"): -2.5, ("would", "not", "recommend"): -2.4,
    ("not", "recommend"): -2.2, ("dead", "on", "arrival"): -2.4, ("rip", "off"): -2.4,
    ("value", "for", "money"): 1.5, ("top", "notch"): 2.8, ("thank", "you"): 1.5,
    ("above", "and", "beyond"): 2.5, ("as", "described"): 1.0, ("as", "advertised"): 1.0,
    ("not", "as", "described"): -1.8, ("not", "as", "advertised"): -1.8,
    ("double", "charged"): -2.2, ("charged", "twice"): -2.2, ("went", "missing"): -1.8,
    ("no", "response"): -1.8, ("no", "reply"): -1.8, ("no", "answer"): -1.6,
    ("no", "one"): -0.8, ("nobody", "answered"): -1.8, ("nobody", "replied"): -1.8,
    ("not", "helpful"): -1.8, ("not", "happy"): -1.9, ("not", "bad"): 1.2,
    ("could", "be", "better"): -1.0, ("kept", "crashing"): -2.0, ("keeps", "crashing"): -2.0,
    ("blew", "me", "away"): 2.6, ("in", "perfect", "condition"): 2.4, ("five", "stars"): 2.5,
    ("one", "star"): -2.0, ("zero", "stars"): -2.6, ("money", "back"): 0.0,
    ("took", "a", "long", "time"): -1.8, ("takes", "a", "long", "time"): -1.8,
    ("taking", "a", "long", "time"): -1.8, ("long", "wait"): -1.5, ("long", "time"): -0.6,
    ("too", "long"): -1.4, ("so", "long"): -0.8,
    ("no", "surprises"): 1.2, ("customer", "for", "life"): 2.5, ("not", "ask", "for", "more"): 2.0,
    ("nowhere", "to", "be", "found"): -2.0, ("no", "big", "deal"): 0.8, ("only", "complaint"): -0.6,
    ("dead", "pixels"): -2.0, ("works", "great"): 2.4,
}

BOOSTERS: dict[str, float] = {
    "very": 0.293, "really": 0.293, "extremely": 0.293, "incredibly": 0.293, "super": 0.293,
    "so": 0.293, "totally": 0.293, "absolutely": 0.293, "completely": 0.293, "utterly": 0.293,
    "truly": 0.293, "highly": 0.293, "ridiculously": 0.293, "unbelievably": 0.293,
    "insanely": 0.293, "exceptionally": 0.293, "remarkably": 0.293, "too": 0.293,
    "seriously": 0.293, "terribly": 0.293, "amazingly": 0.293, "beyond": 0.2, "way": 0.2,
    "slightly": -0.293, "somewhat": -0.293, "bit": -0.293, "little": -0.293, "fairly": -0.2,
    "kinda": -0.293, "rather": -0.2, "mildly": -0.293, "partly": -0.2, "marginally": -0.293,
    "pretty": -0.15, "quite": -0.1, "almost": -0.2,
}
# fmt: on

NEGATION_SCALAR = -0.74
_CONTRAST_TRIGGERS = frozenset({"but", "however"})
_PUNCT = frozenset({".", ",", "!", "?", ";", ":"})
_NORMALIZATION_ALPHA = 15.0


@dataclass(frozen=True)
class SentimentScores:
    """Result of :meth:`LexiconSentimentAnalyzer.polarity_scores`."""

    compound: float
    pos: float
    neg: float
    neu: float

    def as_dict(self) -> dict[str, float]:
        return {"compound": self.compound, "pos": self.pos, "neg": self.neg, "neu": self.neu}

    @property
    def label(self) -> str:
        if self.compound >= 0.05:
            return "positive"
        if self.compound <= -0.05:
            return "negative"
        return "neutral"


class LexiconSentimentAnalyzer:
    """Rule-based sentiment scorer (VADER-style) with a domain lexicon."""

    def __init__(
        self,
        word_valence: dict[str, float] | None = None,
        phrase_valence: dict[tuple[str, ...], float] | None = None,
    ):
        self.word_valence = dict(WORD_VALENCE if word_valence is None else word_valence)
        self.phrase_valence = dict(PHRASE_VALENCE if phrase_valence is None else phrase_valence)
        self._max_phrase = max((len(p) for p in self.phrase_valence), default=1)

    # -- tokenisation ------------------------------------------------------
    def _merge_phrases(self, tokens: list[str]) -> list[tuple[str, float | None]]:
        """Greedy longest-match of multi-word expressions.

        Returns ``(token, valence)`` pairs; ``valence`` is ``None`` for
        tokens without lexicon sentiment.
        """
        out: list[tuple[str, float | None]] = []
        i = 0
        while i < len(tokens):
            matched = False
            for n in range(min(self._max_phrase, len(tokens) - i), 1, -1):
                key = tuple(tokens[i : i + n])
                if key in self.phrase_valence:
                    out.append(("_".join(key), self.phrase_valence[key]))
                    i += n
                    matched = True
                    break
            if not matched:
                tok = tokens[i]
                val = self.word_valence.get(tok)
                out.append((tok, val if val else None))
                i += 1
        return out

    # -- scoring -----------------------------------------------------------
    def _valences(self, text: str) -> tuple[list[float], int]:
        tokens = tokenize(expand_contractions(normalize(text)))
        n_exclaim = tokens.count("!")
        merged = self._merge_phrases(tokens)
        words = [t for t, _ in merged]

        valences: list[float] = []
        but_index: int | None = None
        for idx, (tok, val) in enumerate(merged):
            if tok in _PUNCT:
                continue
            if tok in _CONTRAST_TRIGGERS and but_index is None:
                but_index = len(valences)
            if val is None:
                valences.append(0.0)
                continue
            v = val
            sign = 1.0 if v > 0 else -1.0
            # Boosters increase, dampeners decrease the magnitude of the
            # sentiment word they precede (three-token window, with decay).
            for dist, decay in ((1, 1.0), (2, 0.95), (3, 0.9)):
                j = idx - dist
                if j < 0 or words[j] in _PUNCT:
                    break
                scalar = BOOSTERS.get(words[j])
                if scalar:
                    v += sign * scalar * decay
            # A negation in the three preceding tokens flips and damps.
            for dist in (1, 2, 3):
                j = idx - dist
                if j < 0 or words[j] in _PUNCT:
                    break
                if words[j] in NEGATIONS:
                    v *= NEGATION_SCALAR
                    break
            valences.append(v)

        # "but" rule: the part after the contrast carries more weight.
        if but_index is not None:
            valences = [v * 0.5 for v in valences[:but_index]] + [v * 1.5 for v in valences[but_index:]]
        return valences, n_exclaim

    def polarity_scores(self, text: str) -> SentimentScores:
        """Score ``text``; ``compound`` is in [-1, 1]."""
        valences, n_exclaim = self._valences(text)
        total = sum(valences)
        if total:
            total += math.copysign(0.292 * min(n_exclaim, 4), total)
        compound = total / math.sqrt(total * total + _NORMALIZATION_ALPHA) if total else 0.0

        pos_sum = sum(v + 1 for v in valences if v > 0)
        neg_sum = sum(abs(v) + 1 for v in valences if v < 0)
        neu_count = sum(1 for v in valences if v == 0)
        denom = pos_sum + neg_sum + neu_count
        if denom == 0:
            return SentimentScores(0.0, 0.0, 0.0, 1.0)
        return SentimentScores(
            compound=round(compound, 4),
            pos=round(pos_sum / denom, 4),
            neg=round(neg_sum / denom, 4),
            neu=round(neu_count / denom, 4),
        )

    def clause_scores(self, text: str) -> list[tuple[str, float]]:
        """Return ``(clause, compound)`` for every opinion clause in ``text``."""
        return [(c, self.polarity_scores(c).compound) for c in split_clauses(text)]


_DEFAULT_ANALYZER: LexiconSentimentAnalyzer | None = None


def get_analyzer() -> LexiconSentimentAnalyzer:
    """Shared default analyser instance."""
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        _DEFAULT_ANALYZER = LexiconSentimentAnalyzer()
    return _DEFAULT_ANALYZER
