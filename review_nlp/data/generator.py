"""Synthetic, fully-labelled customer review generator.

Public review datasets come with a star rating but no department or issue
labels. To train and evaluate every objective end to end, this module composes
reviews from clause templates. Each clause is about one department and has a
known polarity, strength and (for complaints) a known issue, so every review
gets ground-truth labels:

* ``rating``            1-5 rating implied by the text
* ``stars_given``       the star rating the "customer" clicked; usually equal
  to ``rating`` but sometimes inconsistent with the text, as in real life
* ``feedback_type``     positive / negative / mixed
* ``departments``       every department the review talks about
* ``primary_department`` the department that most needs to act (see
  :func:`primary_department_of`)
* ``issues``            the specific problems raised
* ``segments``          clause-level annotations (for the aspect model)

The generator adds realistic noise (typos, lower-casing, filler sentences,
negated phrases such as "delivery was not late at all", optional openers and
closers) so that models cannot just memorise a handful of strings. Even so,
synthetic data is easier than real data; the hand-written gold set in
``data/gold_dev.jsonl`` and ``data/gold_holdout.jsonl`` give an
out-of-template check.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field

import pandas as pd

from ..taxonomy import (
    BILLING,
    CUSTOMER_SERVICE,
    DELIVERY,
    DEPARTMENTS,
    GENERAL,
    PRODUCT,
    RETURNS,
    WEBSITE,
    issues_for_department,
)

# ---------------------------------------------------------------------------
# Vocabulary used to fill template slots
# ---------------------------------------------------------------------------

PRODUCT_CATEGORIES: dict[str, list[str]] = {
    "elec": [
        "headphones", "blender", "coffee maker", "smart watch", "kettle", "bluetooth speaker",
        "air fryer", "keyboard", "toaster", "monitor", "hair dryer", "mixer", "vacuum cleaner",
        "desk lamp",
    ],
    "wear": ["jacket", "sneakers", "winter coat", "dress", "jeans", "wallet", "backpack", "hoodie"],
    "home": ["phone case", "laptop stand", "water bottle", "yoga mat", "office chair", "suitcase", "tent"],
}
PRODUCTS = [p for items in PRODUCT_CATEGORIES.values() for p in items]
CATEGORY_OF = {p: cat for cat, items in PRODUCT_CATEGORIES.items() for p in items}
GENERIC_NOUNS = ["product", "item", "product", "thing", "purchase"]
SLOTS: dict[str, list[str]] = {
    "pos_s": ["really", "incredibly", "super", "extremely", "very", "remarkably"],
    "pos_m": ["pretty", "fairly", "quite", "reasonably"],
    "neg_s": ["extremely", "incredibly", "ridiculously", "unbelievably", "really", "seriously"],
    "neg_m": ["a bit", "slightly", "a little", "somewhat"],
    "great": ["excellent", "amazing", "fantastic", "outstanding", "superb", "brilliant", "great"],
    "n": [str(i) for i in range(2, 10)] + ["two", "three", "four", "five", "six"],
    "n_small": ["2", "3", "two", "three"],
    "name": ["Sarah", "Mike", "Anna", "James", "Priya", "Carlos", "Fatima", "Tom"],
    "time_ago": ["last month", "two weeks ago", "a few days ago", "last week", "in March"],
    "relative": ["sister", "brother", "mom", "dad", "wife", "husband", "friend", "son"],
    "ordinal": ["first", "second", "third", "fifth"],
}

# ---------------------------------------------------------------------------
# Clause templates: {department: {strength: [templates]}}
# strength 2 = strong opinion, 1 = mild opinion.
# A "cat1|cat2::" prefix restricts a template to those product categories so
# that we do not generate "the dress overheats".
# ---------------------------------------------------------------------------

POSITIVE: dict[str, dict[int, list[str]]] = {
    PRODUCT: {
        2: [
            "the {product} is {pos_s} {great}", "absolutely love the {product}",
            "the quality of the {product} is outstanding", "elec|home::the {product} works perfectly",
            "the {product} exceeded my expectations", "the build quality is top notch",
            "this {product} is the best I have ever owned", "the {product} is {pos_s} well made",
            "elec|home::the {product} looks exactly like the pictures and works flawlessly",
            "I am {pos_s} impressed with the {product}", "the {product} is {great}",
        ],
        1: [
            "the {product} is {pos_m} good", "the {product} does the job", "the {product} works fine",
            "quality is decent for the price", "the {product} is nice", "the {product} is solid",
            "the {product} itself is okay", "the {product} is as described",
            "the {product} seems durable enough", "wear|home::the {product} is {pos_m} comfortable",
        ],
    },
    DELIVERY: {
        2: [
            "delivery was {pos_s} fast", "it arrived {n_small} days early", "shipping was lightning fast",
            "the package arrived well packaged and ahead of schedule", "the courier was super friendly",
            "I got it the very next day", "the parcel arrived in perfect condition",
            "fastest delivery I have ever had", "the delivery driver was {pos_s} polite",
        ],
        1: [
            "delivery was on time", "shipping was {pos_m} quick", "it arrived when promised",
            "the package came in one piece", "delivery was fine",
            "it showed up within the estimated window", "the delivery was not late at all",
            "shipping was {pos_m} fast",
        ],
    },
    CUSTOMER_SERVICE: {
        2: [
            "customer service was {pos_s} helpful", "the support team replied within minutes and fixed everything",
            "the agent was friendly and went above and beyond", "{name} from support was fantastic",
            "customer support was outstanding", "the staff were {pos_s} polite and patient",
            "the support agent solved my problem in one call",
        ],
        1: [
            "customer service answered my question", "support was {pos_m} responsive",
            "the agent was polite", "customer service was okay",
            "I never had to wait long for support", "the support team was {pos_m} helpful",
        ],
    },
    BILLING: {
        2: [
            "the price was {pos_s} fair for what you get", "great value for money",
            "payment was quick and painless", "transparent pricing with no hidden fees",
            "billing was crystal clear", "the price was {great}",
        ],
        1: [
            "the price is reasonable", "payment went through without problems",
            "the invoice was correct", "I was charged exactly what was listed",
            "paying was easy enough", "the price is {pos_m} fair",
        ],
    },
    RETURNS: {
        2: [
            "the return was {pos_s} easy", "I got my refund within two days",
            "returning it was completely hassle free", "they processed my exchange {pos_s} quickly",
            "the refund showed up in my account the same day", "the return policy is {great}",
        ],
        1: [
            "the return process was straightforward", "the refund came through in about a week",
            "returning the item was simple", "wear::exchanging the size was easy enough",
            "they accepted my return without questions",
        ],
    },
    WEBSITE: {
        2: [
            "the website is {pos_s} easy to use", "the app is smooth and intuitive",
            "ordering on the app was effortless", "checkout took less than a minute",
            "the site is fast and well designed", "the app is {great}",
        ],
        1: [
            "the website works fine", "ordering online was simple", "the app is {pos_m} easy to navigate",
            "checkout was quick", "I had no issues logging in", "the website is {pos_m} easy to use",
        ],
    },
}

NEGATIVE: dict[str, dict[int, list[str]]] = {
    "poor_quality": {
        2: [
            "the {product} feels {neg_s} cheap", "the {product} fell apart after {n} days",
            "wear::the material is flimsy and the stitching came undone after a week", "quality is terrible",
            "the {product} is cheaply made junk", "elec|home::the paint started peeling after {n} days",
            "worst quality I have ever seen", "the {product} is poorly made",
        ],
        1: [
            "the quality is {neg_m} disappointing", "the {product} feels a little flimsy",
            "the material could be better", "the finish is {neg_m} rough", "elec|home::it scratches way too easily",
        ],
    },
    "defective_product": {
        2: [
            "elec::the {product} stopped working after {n} days", "it was broken right out of the box",
            "elec::the {product} does not even turn on", "elec::the {product} keeps shutting off",
            "elec::the battery dies within an hour", "elec::the {product} was dead on arrival",
            "the {product} is defective", "elec::the {product} started malfunctioning after a week",
            "wear::the zipper on the {product} broke on the first day",
            "home|wear::the {product} had a big crack in it", "home::the wheels on the {product} broke immediately",
        ],
        1: [
            "elec::the {product} sometimes disconnects", "elec::one of the buttons is {neg_m} sticky",
            "elec::the {product} occasionally overheats", "elec::the battery life is {neg_m} short",
            "wear::the zipper {neg_m} sticks", "home|wear::one of the straps came loose",
            "home::one of the clips is {neg_m} wobbly",
        ],
    },
    "not_as_described": {
        2: [
            "the {product} looks nothing like the pictures", "the colour is completely different from the listing",
            "the description was totally misleading", "it is much smaller than advertised",
            "this is not what was advertised at all", "the {product} is nothing like the description",
        ],
        1: [
            "the colour is {neg_m} different from the photos", "wear::it runs a little small",
            "wear|home::the size is slightly off compared to the description", "it is a bit smaller than I expected",
        ],
    },
    "late_delivery": {
        2: [
            "delivery was {neg_s} late", "it took {n} weeks to arrive",
            "the package showed up {n} days after the promised date", "shipping took forever",
            "my order was delayed again and again", "the delivery was a week late with no updates",
        ],
        1: [
            "delivery was {neg_m} late", "it arrived a day later than expected",
            "shipping was {neg_m} slow", "the package came a couple of days late",
        ],
    },
    "damaged_package": {
        2: [
            "the box arrived completely crushed", "the package was torn open when it arrived",
            "the courier clearly threw the parcel over the fence", "the {product} was dented in transit",
            "everything arrived damaged", "the parcel was soaked and falling apart",
        ],
        1: [
            "the box was {neg_m} dented", "the packaging was slightly damaged",
            "the parcel arrived a little battered",
        ],
    },
    "lost_package": {
        2: [
            "the package never arrived", "tracking said delivered but nothing was at my door",
            "my order got lost in transit", "the parcel went missing for two weeks",
            "I never received my order",
        ],
        1: ["one of my two parcels never showed up", "part of the order went missing"],
    },
    "wrong_item": {
        2: [
            "I received the wrong item", "they sent me a completely different {product}",
            "the order was missing half the items", "they shipped me someone else's order",
            "this is not what I ordered",
        ],
        1: ["they sent the wrong colour", "wear::I got the wrong size", "one small part was missing from the box"],
    },
    "slow_response": {
        2: [
            "customer service took {n} days to respond", "support took forever to reply",
            "I waited on hold for over an hour", "nobody answered my emails for a week",
            "I have sent five messages and still no reply", "it took them ages to get back to me",
        ],
        1: [
            "support was {neg_m} slow to respond", "customer service took a while to reply",
            "I had to wait a bit on hold",
        ],
    },
    "rude_staff": {
        2: [
            "the agent was {neg_s} rude", "the support rep was dismissive and unprofessional",
            "the staff were condescending", "the representative hung up on me", "the manager yelled at me",
        ],
        1: [
            "the agent was {neg_m} rude", "the support person seemed a bit dismissive",
            "the rep had a slightly bad attitude",
        ],
    },
    "unresolved_issue": {
        2: [
            "support could not solve my problem", "they kept transferring me and nothing got fixed",
            "my complaint was never resolved", "customer service gave me copy paste answers that did not help",
            "the support team was completely useless",
        ],
        1: [
            "support only partly fixed the issue", "the agent was not much help",
            "my question was never fully answered",
        ],
    },
    "overcharged": {
        2: [
            "I was charged twice", "they double charged my card",
            "I got billed {n}0 dollars more than the listed price", "they kept charging me after I cancelled",
            "the final amount was way higher than the price at checkout",
        ],
        1: ["I was charged a little more than the listed price", "the bill was slightly higher than expected"],
    },
    "hidden_fees": {
        2: [
            "there were hidden fees at checkout", "surprise shipping fees were added at the end",
            "they slipped in unexpected service charges", "the invoice had extra fees nobody mentioned",
        ],
        1: ["there was a small extra fee I did not expect", "a minor surcharge was added"],
    },
    "payment_failure": {
        2: [
            "my payment kept getting declined even though my card is fine",
            "the payment failed {n_small} times", "they would not accept my card",
            "the payment page threw an error every time",
        ],
        1: ["my card was declined the first time", "payment took a couple of tries to go through"],
    },
    "refund_delay": {
        2: [
            "I am still waiting for my refund after {n} weeks", "the refund took over a month",
            "my money has not been returned yet", "it has been {n} weeks and no refund",
            "where is my refund",
        ],
        1: ["the refund took a bit longer than promised", "the refund was {neg_m} slow"],
    },
    "difficult_return": {
        2: [
            "the return process is a nightmare", "returning the item was ridiculously complicated",
            "they made me pay for return shipping and fill out endless forms", "the return label never came",
            "it is almost impossible to return anything",
        ],
        1: [
            "the return process was {neg_m} confusing", "returning it was a bit of a hassle",
            "the return form was slightly complicated",
        ],
    },
    "refund_denied": {
        2: [
            "they refused to give me a refund", "my refund request was rejected",
            "they denied my return for no reason", "they said I was not eligible for a refund",
            "they would not give me my money back",
        ],
        1: ["they only offered store credit instead of a refund", "my refund was partially denied"],
    },
    "app_crash": {
        2: [
            "the app keeps crashing", "the website was down for hours", "the site kept freezing",
            "the app crashed every time I opened my cart", "the page would not load at all",
        ],
        1: ["the app is {neg_m} buggy", "the website lags a little", "the app froze once or twice"],
    },
    "checkout_problem": {
        2: [
            "checkout kept failing", "I could not complete my order on the website",
            "the promo code would not apply at checkout", "my cart kept emptying itself",
            "the checkout page was broken",
        ],
        1: [
            "checkout was {neg_m} clunky", "the discount code took a few tries to work",
            "the checkout page was a little confusing",
        ],
    },
    "login_problem": {
        2: [
            "I could not log into my account", "password reset emails never arrive",
            "the app keeps logging me out", "my account got locked for no reason",
            "the verification code never came",
        ],
        1: ["logging in was {neg_m} annoying", "I had to reset my password twice", "the login page is a bit slow"],
    },
}

OPENERS = [
    "I ordered a {product} {time_ago}", "bought the {product} as a gift for my {relative}",
    "this was my {ordinal} order from this store", "I have been shopping here for years",
    "ordered a {product} for my home office", "got this {product} during the sale",
    "placed an order {time_ago}",
]
FILLERS = ["I use it every day", "I needed it for a trip", "I compared a few shops before buying"]
CLOSERS: dict[int, list[str]] = {
    5: ["Highly recommend!", "Five stars!", "Will definitely order again.", "Couldn't be happier.",
        "Absolutely love it.", "Best purchase this year."],
    4: ["Overall a good experience.", "Would buy again.", "Pretty happy overall.", "Recommended.",
        "Good experience overall."],
    3: ["It's okay overall.", "Mixed feelings about this one.", "Average experience.",
        "Not sure I'd order again.", "It's fine, nothing special.", "Some good, some bad."],
    2: ["Pretty disappointed overall.", "Probably won't order again.", "Not what I hoped for.",
        "Expected better."],
    1: ["Worst experience ever.", "Avoid this store!", "Never ordering again.", "Total waste of money.",
        "Absolutely terrible.", "Zero stars if I could."],
}

CONTRAST = {
    "any": [", but ", ". However, ", ". That said, ", ", although ", " but "],
    "negative": [". Unfortunately, ", ". Sadly, "],
    "positive": [". On the plus side, ", ". On the bright side, ", ". Luckily, "],
}
# Softer ways to raise a minor complaint in an otherwise happy review.
SOFT_NEGATIVE = [". Only complaint: ", ". My only gripe is that ", ". The only downside is that ",
                 ". Minor issue: ", ", although "]
SOFTENERS = [", but no big deal", ", not a big deal though", ", but I can live with that"]
SAME = {
    "any": [" and ", ", and ", ". ", ". Also, "],
    "negative": [". On top of that, ", ". To make matters worse, ", ". And "],
    "positive": [". Plus, ", ". On top of that, "],
}

DEPARTMENT_WEIGHTS = {PRODUCT: 0.30, DELIVERY: 0.22, CUSTOMER_SERVICE: 0.17, BILLING: 0.10, RETURNS: 0.10, WEBSITE: 0.11}
RATING_WEIGHTS = {1: 0.20, 2: 0.17, 3: 0.20, 4: 0.20, 5: 0.23}


@dataclass
class Segment:
    text: str
    department: str
    polarity: str  # positive | negative | neutral
    strength: int = 0
    issue: str | None = None


def primary_department_of(aspects: list[Segment]) -> str:
    """Labelling policy for the department that most needs to act.

    1. Only complaints count if there are any.
    2. Customer Service is demoted when another department also has a
       complaint: people usually contact support *because of* a problem
       elsewhere (the root cause).
    3. Stronger complaints win; ties go to the one mentioned first.
    4. Without complaints, the strongest (then first) praised department.
    """
    negatives = [a for a in aspects if a.polarity == "negative"]
    pool = negatives or [a for a in aspects if a.department != GENERAL]
    if negatives and any(a.department != CUSTOMER_SERVICE for a in negatives):
        pool = [a for a in negatives if a.department != CUSTOMER_SERVICE]
    return sorted(enumerate(pool), key=lambda ia: (-ia[1].strength, ia[0]))[0][1].department


@dataclass
class Review:
    text: str
    rating: int
    stars_given: int
    feedback_type: str
    departments: list[str]
    primary_department: str
    issues: list[str]
    segments: list[Segment] = field(default_factory=list)


class ReviewGenerator:
    """Compose labelled reviews from templates. Deterministic for a given seed."""

    def __init__(
        self,
        seed: int = 42,
        typo_rate: float = 0.15,
        lowercase_rate: float = 0.08,
        rating_noise: float = 0.05,
        star_mismatch_rate: float = 0.10,
        generic_noun_rate: float = 0.25,
    ):
        self.rng = random.Random(seed)
        self.typo_rate = typo_rate
        self.lowercase_rate = lowercase_rate
        self.rating_noise = rating_noise
        self.star_mismatch_rate = star_mismatch_rate
        self.generic_noun_rate = generic_noun_rate

    # -- helpers -------------------------------------------------------------
    def _choose(self, templates: list[str], product: str) -> str:
        """Pick a template that is valid for ``product``'s category."""
        category = CATEGORY_OF.get(product)
        valid = [t for t in templates if "::" not in t or category in t.split("::", 1)[0].split("|")]
        template = self.rng.choice(valid or [t for t in templates if "::" not in t])
        return template.split("::", 1)[-1]

    def _fill(self, template: str, product: str) -> str:
        def repl(m: re.Match[str]) -> str:
            key = m.group(1)
            return product if key == "product" else self.rng.choice(SLOTS[key])

        return re.sub(r"\{(\w+)\}", repl, template)

    def _pick_departments(self, k: int) -> list[str]:
        depts = list(DEPARTMENT_WEIGHTS)
        weights = list(DEPARTMENT_WEIGHTS.values())
        chosen: list[str] = []
        while len(chosen) < k:
            d = self.rng.choices(depts, weights)[0]
            if d not in chosen:
                chosen.append(d)
        return chosen

    def _aspect(self, dept: str, polarity: str, strength: int, product: str) -> Segment:
        if polarity == "positive":
            text = self._fill(self._choose(POSITIVE[dept][strength], product), product)
            return Segment(text, dept, "positive", strength)
        issue = self.rng.choice(issues_for_department(dept))
        text = self._fill(self._choose(NEGATIVE[issue][strength], product), product)
        return Segment(text, dept, "negative", strength, issue)

    def _plan(self, rating: int) -> list[tuple[str, int]]:
        """Return (polarity, strength) for each aspect, given the target rating."""
        r = self.rng.random
        strong = lambda p: 2 if r() < p else 1  # noqa: E731
        if rating == 5:
            return [("positive", strong(0.75)) for _ in range(self.rng.choice([1, 1, 2, 2, 3]))]
        if rating == 4:
            plan = [("positive", strong(0.4)) for _ in range(self.rng.choice([1, 2, 2, 3]))]
            if r() < 0.35:
                plan.append(("negative", 1))
            return plan
        if rating == 3:
            choice = self.rng.choice(["1+1", "1+1", "2+1", "1+2"])
            n_pos, n_neg = (int(x) for x in choice.split("+"))
            return [("positive", strong(0.3)) for _ in range(n_pos)] + [
                ("negative", strong(0.3)) for _ in range(n_neg)
            ]
        if rating == 2:
            plan = [("negative", strong(0.5)) for _ in range(self.rng.choice([1, 1, 2]))]
            if r() < 0.4:
                plan.insert(0, ("positive", strong(0.4)))
            return plan
        plan = [("negative", strong(0.85)) for _ in range(self.rng.choice([1, 2, 2, 3]))]
        if r() < 0.12:
            plan.insert(0, ("positive", 1))
        return plan

    def _join(self, segments: list[Segment], rating: int) -> str:
        text = segments[0].text
        for prev, cur in zip(segments, segments[1:]):
            if cur.department == GENERAL or prev.department == GENERAL:
                connector = ". "
            elif rating >= 4 and cur.polarity == "negative" and self.rng.random() < 0.6:
                connector = self.rng.choice(SOFT_NEGATIVE)
            elif prev.polarity != cur.polarity:
                options = CONTRAST["any"] + CONTRAST[cur.polarity]
                connector = self.rng.choice(options)
            else:
                options = SAME["any"] + SAME[cur.polarity]
                connector = self.rng.choice(options)
            text += connector + cur.text
        return text

    @staticmethod
    def _capitalise(text: str) -> str:
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return re.sub(r"\bi\b", "I", text)

    def _typo(self, text: str) -> str:
        words = text.split(" ")
        candidates = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if not candidates:
            return text
        i = self.rng.choice(candidates)
        w = words[i]
        j = self.rng.randrange(1, len(w) - 1)
        if self.rng.random() < 0.5:
            w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]  # swap two letters
        else:
            w = w[:j] + w[j + 1 :]  # drop a letter
        words[i] = w
        return " ".join(words)

    # -- main entry point ------------------------------------------------------
    def generate_one(self) -> Review:
        rating = self.rng.choices(list(RATING_WEIGHTS), list(RATING_WEIGHTS.values()))[0]
        product = self.rng.choice(PRODUCTS)
        plan = self._plan(rating)
        departments = self._pick_departments(len(plan))
        aspects = [self._aspect(d, pol, s, product) for d, (pol, s) in zip(departments, plan)]
        if self.rng.random() < self.generic_noun_rate:
            # Many people just write "the product" / "the item".
            generic = self.rng.choice(GENERIC_NOUNS)
            for a in aspects:
                a.text = re.sub(rf"\b{re.escape(product)}\b", generic, a.text)
        if rating in (1, 2, 3) and self.rng.random() < 0.3:
            self.rng.shuffle(aspects)  # complaints do not always come last

        segments: list[Segment] = []
        if self.rng.random() < 0.35:
            segments.append(Segment(self._fill(self.rng.choice(OPENERS), product), GENERAL, "neutral"))
        segments.extend(aspects)
        if self.rng.random() < 0.08:
            segments.insert(len(segments) // 2 + 1, Segment(self.rng.choice(FILLERS), GENERAL, "neutral"))

        for a in aspects:
            if rating >= 4 and a.polarity == "negative" and self.rng.random() < 0.25:
                a.text += self.rng.choice(SOFTENERS)
        text = self._join(segments, rating)
        negatives = [a for a in aspects if a.polarity == "negative"]
        # One-star reviews are angry: a single complaint gets an angry closer.
        force_closer = rating == 1 and len(negatives) == 1
        if force_closer or self.rng.random() < 0.6:
            closer = self.rng.choice(CLOSERS[rating])
            polarity = "positive" if rating >= 4 else "negative" if rating <= 2 else "neutral"
            segments.append(Segment(closer.rstrip(".!"), GENERAL, polarity))
            text = text.rstrip(".") + ". " + closer
        else:
            strong_aspect = any(a.strength == 2 for a in aspects)
            text += "!" if strong_aspect and self.rng.random() < 0.3 else "."
        text = self._capitalise(text)
        if self.rng.random() < self.typo_rate:
            text = self._typo(text)
        if self.rng.random() < self.lowercase_rate:
            text = text.lower()

        polarities = {a.polarity for a in aspects}
        feedback_type = "mixed" if len(polarities) == 2 else polarities.pop()

        primary = primary_department_of(aspects)

        noisy_rating = rating
        if self.rng.random() < self.rating_noise:
            noisy_rating = min(5, max(1, rating + self.rng.choice([-1, 1])))
        stars_given = noisy_rating
        if self.rng.random() < self.star_mismatch_rate:
            stars_given = 6 - noisy_rating if noisy_rating != 3 else self.rng.choice([1, 5])

        issues = list(dict.fromkeys(a.issue for a in negatives if a.issue))
        dept_order = [d for d in DEPARTMENTS if d in {a.department for a in aspects}]
        return Review(text, noisy_rating, stars_given, feedback_type, dept_order, primary, issues, segments)

    def generate(self, n: int) -> list[Review]:
        return [self.generate_one() for _ in range(n)]


def generate_dataset(n: int = 6000, seed: int = 42, **kwargs) -> pd.DataFrame:
    """Generate ``n`` labelled reviews as a DataFrame (list columns are pipe-joined)."""
    gen = ReviewGenerator(seed=seed, **kwargs)
    rows = []
    for i, review in enumerate(gen.generate(n)):
        rows.append(
            {
                "review_id": f"syn-{i:05d}",
                "text": review.text,
                "rating": review.rating,
                "stars_given": review.stars_given,
                "feedback_type": review.feedback_type,
                "departments": "|".join(review.departments),
                "primary_department": review.primary_department,
                "issues": "|".join(review.issues),
                "segments": json.dumps([asdict(s) for s in review.segments]),
            }
        )
    return pd.DataFrame(rows)
