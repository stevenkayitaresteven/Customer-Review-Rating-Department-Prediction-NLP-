"""Label taxonomy shared by the data generator, the rule engine and the models.

Departments are the teams a review can be routed to. Each issue belongs to
exactly one department, so a detected issue also tells us who should act on it.
"""

from __future__ import annotations

from dataclasses import dataclass

PRODUCT = "Product"
DELIVERY = "Delivery"
CUSTOMER_SERVICE = "Customer Service"
BILLING = "Billing & Payments"
RETURNS = "Returns & Refunds"
WEBSITE = "Website & App"

#: Label used for clauses that do not talk about any department
#: ("I bought this last month", "Overall I'm happy").
GENERAL = "General"

DEPARTMENTS: tuple[str, ...] = (PRODUCT, DELIVERY, CUSTOMER_SERVICE, BILLING, RETURNS, WEBSITE)

FEEDBACK_TYPES: tuple[str, ...] = ("positive", "negative", "mixed")

RATINGS: tuple[int, ...] = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Issue:
    """A specific, actionable problem a customer can raise."""

    key: str
    label: str
    department: str
    description: str


ISSUES: tuple[Issue, ...] = (
    # Product
    Issue("poor_quality", "Poor quality", PRODUCT, "Cheap materials, flimsy build, falls apart quickly."),
    Issue("defective_product", "Defective product", PRODUCT, "Item is broken, stops working or malfunctions."),
    Issue("not_as_described", "Not as described", PRODUCT, "Looks or behaves differently from the listing."),
    # Delivery
    Issue("late_delivery", "Late delivery", DELIVERY, "Order arrived late or shipping took too long."),
    Issue("damaged_package", "Damaged package", DELIVERY, "Parcel or item damaged in transit."),
    Issue("lost_package", "Lost package", DELIVERY, "Order never arrived or went missing."),
    Issue("wrong_item", "Wrong item delivered", DELIVERY, "A different item, size or colour was sent."),
    # Customer service
    Issue("slow_response", "Slow response", CUSTOMER_SERVICE, "Support took a long time to reply."),
    Issue("rude_staff", "Rude staff", CUSTOMER_SERVICE, "Agents were rude, dismissive or unprofessional."),
    Issue("unresolved_issue", "Unresolved issue", CUSTOMER_SERVICE, "Support did not fix the problem."),
    # Billing & payments
    Issue("overcharged", "Overcharged", BILLING, "Charged twice or more than the listed price."),
    Issue("hidden_fees", "Hidden fees", BILLING, "Unexpected fees or charges were added."),
    Issue("payment_failure", "Payment failure", BILLING, "Payment was declined or failed."),
    # Returns & refunds
    Issue("refund_delay", "Refund delay", RETURNS, "Refund took too long or has not arrived."),
    Issue("difficult_return", "Difficult return process", RETURNS, "Returning the item was a hassle."),
    Issue("refund_denied", "Refund denied", RETURNS, "Refund or return request was refused."),
    # Website & app
    Issue("app_crash", "App / website crash", WEBSITE, "The site or app crashed, froze or was down."),
    Issue("checkout_problem", "Checkout problem", WEBSITE, "Could not complete the order online."),
    Issue("login_problem", "Login problem", WEBSITE, "Could not sign in or stay logged in."),
)

ISSUE_KEYS: tuple[str, ...] = tuple(issue.key for issue in ISSUES)
ISSUES_BY_KEY: dict[str, Issue] = {issue.key: issue for issue in ISSUES}


def issue_department(issue_key: str) -> str:
    """Return the department responsible for ``issue_key``."""
    return ISSUES_BY_KEY[issue_key].department


def issues_for_department(department: str) -> list[str]:
    """Return the issue keys owned by ``department``."""
    return [issue.key for issue in ISSUES if issue.department == department]


#: Keywords that signal a department is being talked about. Used for weak
#: labelling of unlabelled data and as a fallback for the aspect detector.
DEPARTMENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    PRODUCT: (
        "product", "quality", "item", "material", "build", "design", "size", "fit", "colour", "color",
        "works", "battery", "stitching", "fabric", "durable", "sturdy", "flimsy", "broke", "defective",
        "pictures", "listing", "description", "sound", "screen", "comfortable", "working",
        "made",
    ),
    DELIVERY: (
        "delivery", "delivered", "deliver", "shipping", "shipped", "ship", "courier", "package",
        "parcel", "arrived", "arrive", "arrival", "driver", "tracking", "transit", "dispatch",
        "postman", "box", "doorstep", "carrier",
    ),
    CUSTOMER_SERVICE: (
        "customer service", "support", "agent", "representative", "rep", "staff", "helpdesk",
        "help desk", "chat", "call center", "call centre", "on hold", "hotline", "replied", "reply",
        "respond", "response", "complaint", "manager", "employee", "operator",
    ),
    BILLING: (
        "charged", "charge", "billing", "billed", "bill", "invoice", "payment", "pay", "paid",
        "card", "fee", "fees", "price", "pricing", "cost", "checkout total", "transaction",
        "declined", "overcharged", "subscription",
    ),
    RETURNS: (
        "return", "returns", "returned", "returning", "refund", "refunded", "money back",
        "exchange", "return label", "rma", "store credit",
    ),
    WEBSITE: (
        "website", "site", "app", "application", "checkout", "cart", "login", "log in", "sign in",
        "password", "account", "page", "crash", "crashed", "crashes", "bug", "glitch", "interface",
        "promo code", "browser",
    ),
}
