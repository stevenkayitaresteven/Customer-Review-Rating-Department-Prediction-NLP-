"""Rule-based issue extraction and keyword-based department detection.

The rules are hand-written, negation-aware regular expressions. They are
precise and come with an evidence span (the clause that matched), which makes
them a good complement to the statistical issue classifier: the hybrid
extractor in :mod:`review_nlp.models` uses both.

Patterns run on text that went through :func:`normalize` and
:func:`expand_contractions`, so they only need to handle lower-case text,
``did not`` instead of ``didn't``, and the ``num`` placeholder for digits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .preprocessing import NEGATIONS, expand_contractions, normalize, split_clauses, tokenize
from .taxonomy import DEPARTMENT_KEYWORDS, ISSUES_BY_KEY

_W = r"(?:\w+\s+)"  # one filler word followed by whitespace


@dataclass(frozen=True)
class Rule:
    """A pattern for one issue.

    ``negation_ok`` marks patterns that already contain their own negation
    ("never arrived", "would not turn on"), so a preceding negation word must
    not cancel them. ``exclude`` vetoes a match when the clause also matches
    it (e.g. "the reset *link* does not work" is not a defective product).
    """

    issue: str
    pattern: re.Pattern[str]
    negation_ok: bool = False
    exclude: re.Pattern[str] | None = None


def _rules(issue: str, *patterns: str, negation_ok: bool = False, exclude: str | None = None) -> list[Rule]:
    veto = re.compile(exclude) if exclude else None
    return [Rule(issue, re.compile(p), negation_ok, veto) for p in patterns]


# Clauses about software, payments or communication are not product defects.
_NOT_A_PRODUCT = (
    r"\b(link|code|coupon|promo|voucher|app|website|site|page|login|log\s+in|password|card|payment|"
    r"checkout|email|tracking|account|label|refund|support|chat|phone\s+line)\b"
)
# "the return label never arrived" is not a lost parcel.
_NOT_A_PARCEL = r"\b(label|refund|code|email|reply|response|link|money|confirmation|invoice|callback|answer)\b"


RULES: list[Rule] = [
    # ------------------------------------------------------------------ Product
    *_rules(
        "poor_quality",
        r"\b(poor|bad|low|terrible|awful|cheap|horrible|lousy|shoddy|questionable)\s+(build\s+)?quality\b",
        rf"\bquality\s+(is|was|seems|feels|felt)\s+{_W}?(poor|bad|terrible|awful|low|cheap|horrible|disappointing|lacking|subpar|rubbish)\b",
        r"\b(feels?|felt|looks?|looked|seems?|seemed)\s+(\S+\s+){0,2}(cheap|cheaply\s+made|flimsy|fragile|shoddy|plasticky)\b",
        rf"\b(is|was|are|were)\s+{_W}?(cheaply\s+made|flimsy|fragile|shoddy|plasticky)\b",
        r"\b(material|fabric|plastic|build|construction|finish|stitching|buckle|strap|handle|zipper|frame|parts?|sole|seams?)\s+(\S+\s+){0,3}(cheap|flimsy|fragile|shoddy|plasticky|thin|see-through|poor)\b",
        r"\b(fraying|frayed|snapped|ripped|tore|torn|peeling|cracked)\s+(after|within|on\s+(its|the)\s+first)\b",
        r"\b(already|started)\s+(fraying|peeling|falling\s+apart|coming\s+apart|ripping|cracking)\b",
        r"\b(handle|strap|zipper|buckle|leg|wheel|hinge|heel|button)s?\s+(snapped|broke|cracked|fell\s+off|came\s+off)\b",
        r"\b(flimsy|shoddy|cheaply made|poorly made|badly made|poorly built|badly built|cheap materials?)\b",
        r"\b(fell|falls|falling|came|coming)\s+apart\b",
        rf"\b(stitching|seams?|zipper|handle|strap|sole|buttons?|threads?|fabric|legs?|hinges?)\s+{_W}{{0,2}}(came\s+(undone|loose|off)|ripped|tore|broke|snapped|fell\s+off|frayed|split|cracked|peeled)\b",
        r"\b(ripped|tore|frayed|pilled|faded|peeled|peeling|cracked|rusted)\s+after\b",
        r"\b(wore|worn)\s+out\s+(after|within|in)\b",
        r"\bscratch(es)?\s+(way\s+too\s+|too\s+|very\s+|really\s+)?easily\b",
    ),
    *_rules(
        "poor_quality",
        r"\bnot\s+(durable|sturdy|well made)\b",
        negation_ok=True,
    ),
    *_rules(
        "defective_product",
        r"\b(stopped|stops|quit|quits)\s+(working|charging|functioning)\b",
        r"\b(dead|stuck)\s+pixels?\b",
        r"\b(broke|died|stopped\s+working|quit\s+working|broke\s+down)\s+(\w+\s+)?(after|within)\s+(a|an|one|num|two|three|four|five|six|a\s+few|\w+)\s+(day|days|week|weeks|month|months|uses?)\b",
        r"\b(defective|faulty|malfunction\w*|dead\s+on\s+arrival|doa|short[- ]circuit\w*)\b",
        r"\bbroken\s+(out\s+of\s+the\s+box|right\s+out\s+of\s+the\s+box)\b",
        rf"\bbattery\s+{_W}?(dies|died|drains|drained|lasts\s+only|barely\s+lasts)\b",
        r"\b(keeps|kept)\s+(shutting\s+(off|down)|turning\s+off|disconnecting|restarting|overheating|leaking|beeping)\b",
        r"\b(overheats|overheating|leaks|leaking)\b",
        exclude=_NOT_A_PRODUCT,
    ),
    *_rules(
        "defective_product",
        r"\b(does|did|do|would|will|could)\s+not\s+(work|turn\s+on|power\s+on|charge|start|function|connect|pair|hold\s+a\s+charge)\b",
        r"\b(not|never)\s+(working|worked)\b",
        r"\bcan\s+not\s+get\s+it\s+to\s+(work|turn\s+on|charge)\b",
        r"\b(does|did|will|would)\s+not\s+(close|open|fit|lock|seal|stay\s+closed|stay\s+on)\s+(properly|correctly|right|at\s+all)\b",
        negation_ok=True,
        exclude=_NOT_A_PRODUCT,
    ),
    *_rules(
        "not_as_described",
        rf"\b(looks?|looked|is|was|are|were)\s+(completely\s+|totally\s+|very\s+|much\s+|quite\s+)?different\s+(from|than|to)\s+(the\s+|its\s+)?(pictures?|photos?|images?|listing|description|website|ad|advert)\b",
        r"\b(misleading|inaccurate|false|deceptive|wrong)\s+(product\s+)?(description|listing|pictures?|photos?|advertising|ad|images?|specs?)\b",
        rf"\b(description|listing|pictures?|photos?)\s+(is|was|are|were)\s+{_W}?(misleading|wrong|inaccurate|false|deceptive)\b",
        r"\b(much|way|far|a\s+lot|significantly)\s+(smaller|bigger|larger|thinner|lighter|darker|shorter)\s+than\s+(described|advertised|expected|pictured|shown|it\s+looks|in\s+the\s+pictures?)\b",
        r"\b(runs?|ran)\s+(very\s+|way\s+|really\s+|super\s+)?(small|large|big|narrow)\b",
        r"\b(colou?r|size|material|fabric)\s+(is|was)\s+(completely\s+|totally\s+)?(different|off)\b",
    ),
    *_rules(
        "not_as_described",
        r"\bnot\s+(as|what\s+was)\s+(described|advertised|pictured|shown)\b",
        r"\bnothing\s+like\s+(the\s+|its\s+)?(pictures?|photos?|images?|description|listing|ad|advert)\b",
        r"\bdoes\s+not\s+(match|look\s+like)\s+(the\s+)?(description|pictures?|photos?|listing|images?)\b",
        negation_ok=True,
    ),
    # ------------------------------------------- Product: everyday review phrasing
    # Added after reading low-star Amazon reviews from the training pool that
    # the rules above missed (never the hand-labelled evaluation reviews).
    *_rules(
        "poor_quality",
        r"\bpiece\s+of\s+(junk|garbage|crap|trash|sh\w+)\b",
        r"\b(total|complete|absolute|cheap|pure|utter|overpriced)\s+(junk|garbage|crap|trash|rubbish)\b",
        r"\b(is|was|are|were)\s+(\w+\s+)?(junk|garbage|crap|rubbish)\b",
        r"\bwhat\s+(a\s+)?(junk|garbage|crap|piece\s+of\s+junk)\b",
        r"\b(poorly|badly|cheaply)\s+(constructed|designed|stitched|sewn|manufactured|put\s+together)\b",
        r"\b(horribly|incredibly|extremely|really|very|super)\s+cheap(ly)?\s+(made|built|quality|plastic|material)\b",
        r"\bhorribly\s+cheap\b",
        r"\bcheap\s+(junk|plastic|materials?|knock-?offs?|imitation)\b",
        r"\b(items|products|things|toys|pieces)\s+(are|were)\s+(\w+\s+)?cheap\b",
        r"\b(poor|bad|low|terrible|awful|horrible)\s+(picture|sound|print|audio|video|image|build|print)\s+quality\b",
        r"\bonly\s+(lasted|made\s+it|held\s+up)\b",
        r"\b(lasted|last)\s+(only\s+)?(a|one|two|a\s+few|a\s+couple(\s+of)?)\s+(days?|weeks?|months?|uses?|washes)\b",
    ),
    *_rules(
        "poor_quality",
        r"\bquality\s+(is|was|are|were)\s+not\s+(good|great|very\s+good|that\s+good|there)\b",
        r"\bnot\s+(as\s+)?(great|good)\s+(in|of)\s+quality\b",
        r"\b(did|does|do|will|would)\s+not\s+(last|hold\s+up)\b",
        negation_ok=True,
    ),
    *_rules(
        "defective_product",
        r"\bonly\s+worked\s+(once|twice|a\s+few\s+times|for\s+(a|one|two|num|a\s+few)\s+\w+)\b",
        r"\b(stopped|quit)\s+(\w+\s+)?working\b",
        r"\b(arrived|came)\s+(dead|not\s+working)\b",
        r"\b(never|not)\s+activated\b",
        r"\bno\s+balance\b",
        exclude=r"\b(app|website|site|login|password|account|email|link)\b",
    ),
    *_rules(
        "defective_product",
        r"\b(does|did|do|would|will|could)\s+not\s+(stick|stay\s+(on|put|in\s+place|closed)|read|recognize|detect|respond|spin|heat\s+up|cool|hold)\b",
        negation_ok=True,
        exclude=_NOT_A_PRODUCT,
    ),
    *_rules(
        "not_as_described",
        r"\b(misrepresented|misleading|mislabeled|mislabelled)\b",
        r"\b(knock-?off|counterfeit)\b",
        r"\b(is|was|are|were|it\s+is|it\s+was)\s+(a\s+)?fake\b",
        r"\bsupposed\s+to\s+(be|have|come\s+with|include|contain)\b",
    ),
    *_rules(
        "not_as_described",
        r"\bnot\s+(genuine|authentic|the\s+real\s+(one|thing|box|product))\b",
        r"\bnot\s+what\s+(i|we)\s+(expected|ordered|was\s+expecting)\b",
        negation_ok=True,
    ),
    *_rules(
        "app_crash",
        r"\b(just|keeps|kept|it)\s+(crashes|crashing|freezes|freezing)\b",
        r"\b(would|does|did|will)\s+not\s+(even\s+)?(load|open|launch)\b",
        r"\b(video|stream|streaming|picture|sound)\s+(\w+\s+)?(lagged|lags|lagging|buffer\w*|skipped|skips)\b",
        negation_ok=True,
    ),
    # ----------------------------------------------------------------- Delivery
    *_rules(
        "late_delivery",
        rf"\b(arrived|came|delivered|got\s+here|showed\s+up|turned\s+up)\s+{_W}{{0,3}}late\b",
        rf"\b(delivery|shipping|order|package|parcel|shipment|dispatch)\s+{_W}{{0,3}}(late|delayed|overdue)\b",
        r"\b(late|delayed|slow)\s+(delivery|shipping|shipment|dispatch)\b",
        rf"\btook\s+{_W}{{0,3}}(days|weeks|months|forever|ages)\s+(to\s+)?(arrive|ship|deliver|be\s+delivered|be\s+shipped|get\s+here|come|reach\s+me|show\s+up)\b",
        r"\b(shipping|delivery|shipment)\s+(took|takes|was\s+taking)\s+(forever|ages|too\s+long|so\s+long|way\s+too\s+long|a\s+long\s+time|num\s+\w+)\b",
        r"\b(past|after|beyond|missed|well\s+past)\s+(the\s+)?(promised|estimated|expected|delivery|guaranteed|scheduled)\s+(delivery\s+)?(date|window|time|day)\b",
        rf"\bdelay(s|ed)?\s+(in|with|on)\s+(the\s+|my\s+)?(delivery|shipping|shipment|order)\b",
        r"\bdelayed\s+(again|multiple\s+times|twice|several\s+times|repeatedly)\b",
        r"\b(num|\w+)\s+(days|weeks)\s+late\b",
        r"\b(delivery|shipping|shipment|order|package|parcel)\s+took\s+(\w+\s+){0,2}(longer|too\s+long|so\s+long|forever|ages)\b",
        r"\b(arrived|came|showed\s+up|turned\s+up|got\s+here)\s+(\w+\s+){0,4}later\s+than\s+(expected|promised|estimated|advertised|quoted|stated)\b",
        r"\bstill\s+(says|shows|showing|saying|stuck\s+(in|on|at)|in|on)\s+\W?(processing|pending|in\s+transit|preparing|awaiting\s+dispatch)\b",
        r"\bshipping\s+(was|is)\s+(\w+\s+)?slow\b",
    ),
    *_rules(
        "late_delivery",
        r"\b(still|has|have|had|is|was)\s+(still\s+)?not\s+(arrived|shipped|been\s+shipped|been\s+dispatched|dispatched)\b",
        negation_ok=True,
    ),
    *_rules(
        "damaged_package",
        rf"\b(package|parcel|box|packaging|item|order|product|it|everything)\s+{_W}{{0,2}}(arrived|came|was|were|showed\s+up|got\s+here)\s+{_W}{{0,2}}(badly\s+|completely\s+)?(damaged|crushed|dented|smashed|broken|torn|wet|soaked|cracked|shattered|squashed|ripped)\b",
        r"\b(damaged|crushed|dented|smashed|torn|soaked|squashed|ripped|wet|battered)\s+(package|parcel|box|packaging)\b",
        r"\b(damaged|broken|broke|crushed)\s+(in|during)\s+(transit|shipping|delivery|shipment)\b",
        r"\b(ripped|torn)\s+open\b",
        r"\b(thrown|threw|tossed|dropped|chucked)\s+(\w+\s+){0,3}(over\s+(the|my|our)\s+(fence|gate|wall)|on\s+the\s+(ground|porch|floor|doorstep)|in\s+the\s+rain)\b",
        r"\b(arrived|came|showed\s+up|turned\s+up|delivered)\s+(\w+\s+){0,2}(damaged|crushed|dented|smashed|broken|torn|cracked|shattered|squashed|wet|soaked|in\s+pieces)\b",
        r"\b(contents?|everything\s+inside|inside|items?)\s+(was|were|got)\s+(\w+\s+)?(smashed|broken|crushed|damaged|soaked|ruined|shattered)\b",
        r"\bleft\s+(\w+\s+){0,3}in\s+the\s+rain\b",
        r"\b(poorly|badly|carelessly)\s+(packaged|packed|wrapped)\b",
    ),
    *_rules(
        "damaged_package",
        r"\bno\s+(bubble\s+wrap|padding|protection|protective\s+packaging)\b",
        negation_ok=True,
    ),
    *_rules(
        "lost_package",
        rf"\b(package|parcel|order|shipment|delivery|item|box)\s+(was|got|went|is|has\s+gone|has\s+been|seems)\s+{_W}?(lost|missing|stolen)\b",
        r"\blost\s+(in\s+transit|in\s+the\s+mail|in\s+the\s+post|my\s+(package|parcel|order|shipment))\b",
        r"\b(marked|shows?|showed|says|said|listed)\s+(as\s+)?delivered\s+(but|however|yet)\b",
        r"\b(went|gone)\s+missing\b",
        r"\bnowhere\s+to\s+be\s+(found|seen)\b",
        exclude=_NOT_A_PARCEL,
    ),
    *_rules(
        "lost_package",
        r"\bnever\s+(arrived|came|showed\s+up|turned\s+up|got\s+delivered|was\s+delivered|made\s+it)\b",
        r"\bnever\s+(received|got)\s+(my|the|it|this|our|an?|anything)\s*(order|package|parcel|item|shipment|delivery|product|stuff)?\b(?!\s+(refund|money|reply|response|answer|email|call))",
        r"\b(did|have|has)\s+(still\s+)?not\s+(receive|received|get|got|gotten)\s+(my|the|our)\s+(order|package|parcel|item|shipment|delivery)\b",
        r"\b(order|package|parcel|item)\s+(was\s+|is\s+)?(still\s+)?not\s+received\b",
        r"\bnever\s+(shipped|sent|dispatched)\s+(it|my|the|our|anything)\b",
        negation_ok=True,
        exclude=_NOT_A_PARCEL,
    ),
    *_rules(
        "wrong_item",
        r"\b(received|got|sent|delivered|shipped|gave)\s+(me\s+|us\s+)?(the\s+|a\s+|an\s+)?(wrong|incorrect|different)\s+(item|product|size|colou?r|model|order|thing|one|version|book|shoes?|part|style)\b",
        rf"\bwrong\s+(item|product|size|colou?r|model|order)\s+{_W}?(was\s+)?(sent|delivered|shipped|arrived|received)\b",
        r"\b(sent|shipped|delivered|received|got)\s+(me\s+)?(someone\s+else|somebody\s+else|a\s+completely\s+different|a\s+totally\s+different)\b",
        rf"\b(items?|parts?|pieces?|accessor\w+|cable|charger|screws?)\s+(was|were|is|are)\s+missing\s+(from|in)\s+(the\s+|my\s+)?(order|package|box|parcel|delivery)\b",
        r"\bmissing\s+(items?|parts?|pieces?)\b",
        r"\b\w+\s+(was|were|is|are)\s+missing\s+(from|in)\s+(the\s+|my\s+)?(order|package|box|parcel|delivery|shipment)\b",
        r"\b(came|arrived)\s+with\s+(the\s+|a\s+|an\s+)?(\w+\s+){0,2}missing\b",
        r"\b(sent|got|received|delivered|shipped)\s+(me\s+)?(\S+\s+){1,6}instead\s+of\s+(my|the|what)\b",
    ),
    *_rules(
        "wrong_item",
        r"\bnot\s+what\s+i\s+(ordered|bought|paid\s+for)\b",
        r"\bnot\s+the\s+(\w+\s+)?(model|item|product|size|colou?r|one|thing|version)\s+i\s+(ordered|bought|paid\s+for|chose|selected)\b",
        negation_ok=True,
    ),
    # --------------------------------------------------------- Customer service
    *_rules(
        "slow_response",
        rf"\b(took|take|takes|taking)\s+{_W}{{0,3}}(days|weeks|hours|forever|ages|a\s+long\s+time|so\s+long|too\s+long)\s+(\w+\s+)?(to\s+)?(respond|reply|answer|get\s+back|call\s+back|hear\s+back|acknowledge)\b",
        rf"\b(waited|waiting|wait|been)\s+{_W}{{0,3}}on\s+hold\b",
        r"\bon\s+hold\s+for\b",
        r"\b(hours?|forever|ages|minutes)\s+on\s+hold\b",
        rf"\b(waited|waiting|wait)\s+{_W}{{0,3}}for\s+(a|an|any)\s+(reply|response|callback|call\s+back|answer)\b",
        r"\b(slow|delayed|late|sluggish)\s+(to\s+)?(respond|reply|response|responses|replies|answers?|support)\b",
        rf"\b(response|reply|wait)\s+(time\s+|times\s+)?(is|was|were)\s+{_W}?(slow|terrible|awful|horrible|ridiculous|painfully\s+slow|too\s+long|so\s+long)\b",
        r"\b(ignored|ignoring|ignores)\s+(my|our|all\s+my)\s+(emails?|messages?|calls?|requests?|tickets?|complaints?|chats?)\b",
        r"\b(emails?|messages?|calls?|tickets?|chats?|complaints?|questions?|requests?)\s+(\w+\s+)?(go|goes|went|remain|remained|are|were|left|still)\s+unanswered\b",
        r"\bunanswered\b",
        r"\b(took|take|takes|taking)\s+(\w+\s+){0,2}(ages|forever|hours|a\s+long\s+time)\s+to\s+(get\s+through|reach\s+(someone|anyone|them|a\s+person)|speak|talk|get\s+hold)\b",
        r"\b(still\s+)?waiting\s+(on|for)\s+(a|an|any)\s+(reply|response|answer|callback|call\s+back)\b",
        r"\b(support|phone|help)\s+line\s+(\w+\s+){0,3}(forever|ages|hours)\b",
    ),
    *_rules(
        "slow_response",
        r"\b(no|never\s+got\s+a|never\s+received\s+a|still\s+no|did\s+not\s+get\s+a|zero|without\s+a|without\s+any)\s+(reply|replies|response|responses|answer|callback|call\s+back)\b",
        r"\b(nobody|no\s+one|never)\s+(ever\s+)?(answered|replied|responded|got\s+back|called\s+back|picked\s+up|answers|replies|responds)\b",
        r"\b(did|have|has|would)\s+not\s+(reply|respond|answer|get\s+back|call\s+back)\b",
        negation_ok=True,
    ),
    *_rules(
        "rude_staff",
        r"\b(rude|impolite|disrespectful|condescending|dismissive|arrogant|unprofessional|hostile|snarky|aggressive|patronizing|patronising|sarcastic|belittling)\b",
        r"\bhung\s+up\s+(on\s+(me|us)|the\s+phone)\b",
        r"\b(yelled|shouted|screamed|laughed|swore)\s+at\s+(me|us)\b",
        r"\b(bad|terrible|awful|horrible|nasty)\s+attitude\b",
        r"\btreated\s+(me|us)\s+(like|badly|poorly)\b",
    ),
    *_rules(
        "unresolved_issue",
        rf"\b(support|service|agent|staff|representative|rep|team|employee|helpdesk|they|operator|advisor)\s+{_W}{{0,2}}(unhelpful|useless|incompetent|clueless|no\s+help|of\s+no\s+help)\b",
        r"\b(unhelpful|useless|incompetent|clueless)\s+(support|service|agent|staff|representatives?|reps?|team|customer\s+service|employees?)\b",
        r"\b(kept|keep|keeps)\s+(transferring|passing|bouncing|redirecting)\s+(me|us)\b",
        r"\b(copy\s+paste|copy\s+and\s+paste|copy-paste|scripted|canned|generic|automated)\s+(answers?|responses?|replies|emails?|messages?)\b",
        r"\bunresolved\b",
        r"\bran\s+(me\s+)?(around\s+)?in\s+circles\b",
        r"\bgave\s+(me\s+)?the\s+runaround\b|\brunaround\b",
    ),
    *_rules(
        "unresolved_issue",
        r"\b(could|can|did|would|will|were|was)\s+not\s+(\w+ly\s+|even\s+)?(help|fix|solve|resolve|sort\s+out|sort|be\s+bothered|do\s+anything)\b",
        rf"\b(problem|issue|complaint|case|ticket|query)\s+(is|was|remains|has|have)\s+(still\s+)?(not|never|been\s+never|yet\s+to\s+be)\s+(been\s+)?(resolved|solved|fixed|addressed|handled|sorted)\b",
        r"\bnever\s+(resolved|fixed|solved|sorted|addressed|handled)\b",
        r"\bno\s+(solution|resolution|help\s+at\s+all)\b",
        r"\bnothing\s+(was|got|has\s+been|ever\s+got)\s+(done|fixed|resolved|sorted)\b",
        negation_ok=True,
    ),
    # --------------------------------------------------------- Billing/payments
    *_rules(
        "overcharged",
        r"\b(charged|billed)\s+(me\s+|us\s+|my\s+card\s+|my\s+account\s+)?(twice|double|two\s+times|three\s+times|multiple\s+times|more\s+than|extra|an\s+extra|again|the\s+wrong\s+amount|full\s+price)\b",
        r"\bdouble[- ]?(charged|billed|charge|charges|charging|billing)\b",
        r"\bover[- ]?charg\w*\b",
        rf"\b(price|amount|total|bill)\s+{_W}{{0,3}}(higher|more)\s+than\s+(the\s+)?(listed|advertised|quoted|shown|displayed|expected|agreed)\b",
        r"\bduplicate\s+(charges?|payments?|transactions?)\b",
        r"\b(still|kept|keep|keeps)\s+(charging|charged|billing|billed)\s+(me\s+|us\s+)?(after|even\s+after|every\s+month)\b",
        r"\bcharged\s+(me\s+)?for\s+(something|an?\s+(\w+\s+){0,2}\w+)\s+i\s+(never|did\s+not)\b",
    ),
    *_rules(
        "hidden_fees",
        r"\bhidden\s+\W*(\w+\s+)?\W*(fees?|charges?|costs?)\b",
        rf"\b(unexpected|surprise|extra|additional|undisclosed|sneaky|random|mysterious|unexplained)\s+{_W}?(fees?|charges?|costs?|surcharges?)\b",
        rf"\b(fees?|charges?|surcharges?)\s+(was|were|got)\s+{_W}?(added|tacked\s+on|slipped\s+in|sneaked\s+in)\b",
        r"\bsurcharges?\b",
    ),
    *_rules(
        "payment_failure",
        r"\b(payment|card|transaction|paypal|credit\s+card|debit\s+card)\s+(\w+\s+){0,2}(declined|rejected|failed|failing|fails|refused|bounced)\b",
        r"\b(payment|transaction)\s+(error|failure|failed|issue|problem)s?\b",
    ),
    *_rules(
        "payment_failure",
        r"\b(could|can|would)\s+not\s+(pay|complete\s+(the\s+|my\s+)?payment|process\s+(the\s+|my\s+)?payment)\b",
        r"\b(would|will|did|does)\s+not\s+accept\s+(my\s+|any\s+)?(card|payment|paypal|credit\s+card)\b",
        r"\b(payment|transaction)\s+(would|did|does|will)\s+not\s+go\s+through\b",
        negation_ok=True,
    ),
    # ------------------------------------------------------- Returns & refunds
    *_rules(
        "refund_delay",
        rf"\b(still\s+)?(waiting|wait|waited)\s+{_W}{{0,3}}(for\s+)?(my|a|the|our)\s+refund\b",
        rf"\brefund\s+{_W}{{0,3}}(took|takes|taking|take)\s+{_W}{{0,2}}(weeks|months|days|forever|ages|too\s+long|so\s+long)\b",
        r"\b(slow|late|delayed)\s+refunds?\b",
        rf"\brefund\s+{_W}?(delayed|is\s+late|still\s+pending|pending|is\s+taking)\b",
        r"\bwhere\s+is\s+my\s+(refund|money)\b",
        r"\bmissing\s+refund\b",
        r"\brefund\s+(\w+\s+){0,4}took\s+(a|one|num|two|three|over\s+a|more\s+than\s+a)\s+(month|months|weeks)\b",
    ),
    *_rules(
        "refund_delay",
        rf"\b(have|has|did|still)\s+{_W}?not\s+(received|got|gotten|seen|been\s+issued|been\s+processed|arrived)\s+{_W}{{0,2}}(refund|money)\b",
        r"\brefund\s+(has|have|is|was)\s+(still\s+)?not\s+(arrived|been\s+processed|been\s+issued|received|come\s+through|showed\s+up|appeared)\b",
        r"\bno\s+refund\s+(yet|after|for)\b",
        r"\bnever\s+(received|got|saw)\s+(my|a|the|any)\s+refund\b",
        rf"\bmoney\s+{_W}{{0,2}}not\s+(been\s+)?(returned|refunded|back)\b",
        negation_ok=True,
    ),
    *_rules(
        "difficult_return",
        rf"\breturn(s|ing)?\s+{_W}{{0,3}}(process|policy|procedure|it|the\s+item|this|them)\s+{_W}{{0,2}}(is|was|were)\s+{_W}?(a\s+)?(nightmare|hassle|pain|complicated|difficult|confusing|impossible|ridiculous|terrible|awful|headache)\b",
        r"\b(difficult|hard|impossible|complicated|painful|a\s+nightmare|a\s+hassle|a\s+pain)\s+(\w+\s+)?to\s+return\b",
        r"\b(had|have|has)\s+to\s+pay\s+(for\s+)?(the\s+)?return\s+(shipping|postage)\b",
        r"\b(endless|too\s+many|so\s+many|lots\s+of)\s+(forms|steps|hoops|paperwork)\b",
        r"\bjump\s+through\s+(\w+\s+)?hoops\b",
        r"\b(pay|paid|charge|charged)\s+(me\s+)?(\S+\s+){0,3}to\s+(send\s+(it\s+|them\s+)?back|return|ship\s+(it\s+)?back)\b",
        r"\breturn\s+(process|policy)\s+(is|was)\s+(a\s+)?(joke|mess|nightmare)\b",
    ),
    *_rules(
        "difficult_return",
        r"\breturn\s+label\s+(never|did\s+not|was\s+not|was\s+never|still\s+has\s+not)\b",
        r"\bno\s+return\s+label\b",
        r"\b(could|can|would|were)\s+not\s+(return|exchange|send\s+it\s+back|send\s+back)\b",
        negation_ok=True,
    ),
    *_rules(
        "refund_denied",
        rf"\b(refused|denied|rejected|declined|refuse|refuses|deny|denies|reject|rejects)\s+{_W}{{0,4}}(refund|return|exchange|claim|money\s+back|warranty)\b",
        rf"\b(refund|return|claim|exchange|warranty)\s+(request\s+|claim\s+)?(was|got|has\s+been|is)\s+{_W}?(denied|rejected|refused|declined)\b",
        r"\bnot\s+eligible\s+for\s+(a\s+)?(refund|return|exchange)\b",
    ),
    *_rules(
        "refund_denied",
        r"\b(would|will|did|does)\s+not\s+(give|issue|offer|process|accept)\s+(me\s+|us\s+)?(a\s+|my\s+|any\s+)?(refund|money\s+back|return)\b",
        r"\bno\s+refunds?\b(?!\s+(yet|after|for))",
        negation_ok=True,
    ),
    # ------------------------------------------------------------ Website & app
    *_rules(
        "app_crash",
        rf"\b(app|website|site|page|application|webpage|web\s+page|browser)\s+{_W}{{0,2}}(crash\w*|froze|freez\w*|frozen|hangs|lag\w*|glitch\w*|buggy|down|offline|timed\s+out|times\s+out|went\s+blank|unresponsive)\b",
        r"\b(error\s+(message|page|code)s?|server\s+error|num\s+error)\b",
        r"\b(keeps|kept|keep)\s+(crashing|freezing|glitching|lagging)\b",
        r"\bfull\s+of\s+(bugs|glitches)\b",
    ),
    *_rules(
        "app_crash",
        r"\b(app|website|site|page)\s+(\w+\s+)?(would|will|did|does)\s+not\s+(load|open|work)\b",
        negation_ok=True,
    ),
    *_rules(
        "checkout_problem",
        rf"\bcheckout\s+{_W}{{0,3}}(failed|fails|failing|broken|error|errors|crashed|bug|glitch|froze|stuck|issue|problem|kept)\b",
        rf"\b(stuck|froze|failed|error|crashed)\s+{_W}{{0,2}}(at|on|during)\s+(the\s+)?(checkout|payment\s+page|cart)\b",
        rf"\b(cart|basket)\s+{_W}{{0,2}}(emptied|empties|emptying|cleared|disappeared|reset|wiped|deleted|lost)\b",
    ),
    *_rules(
        "checkout_problem",
        rf"\b(could|can|would|were)\s+not\s+(complete|place|finish|submit|finalize|finalise)\s+{_W}?(order|purchase|checkout)\b",
        rf"\b(promo|discount|coupon|voucher|gift\s+card)\s*(code\s+)?{_W}{{0,2}}(would\s+not|did\s+not|does\s+not|will\s+not|never|failed\s+to|refused\s+to)\s+(apply|work|be\s+accepted)\b",
        rf"\bcheckout\s+{_W}?(would|did|does|will)\s+not\s+(work|load|go\s+through)\b",
        r"\bcheckout\s+(button|page|process|form)\s+(\w+\s+){0,2}(does\s+nothing|did\s+nothing|is\s+broken|does\s+not\s+work|did\s+not\s+work|not\s+working)\b",
        r"\b(promo|discount|coupon|voucher)\s*(code\s+)?(was|got|is)\s+(\w+\s+)?(rejected|declined|refused|invalid|not\s+accepted)\b",
        negation_ok=True,
    ),
    *_rules(
        "login_problem",
        rf"\b(login|log\s+in|sign\s+in|signin|log-in|sign-in)\s+{_W}{{0,3}}(failed|fails|broken|error|errors|issue|issues|problem|problems|loop)\b",
        r"\b(kept|keeps|keep)\s+(logging|signing|kicking)\s+(me\s+)?out\b",
        r"\b(logs?|logged|logging|kicks?|kicked|signs?|signed)\s+(me|us)\s+out\b",
        r"\berror\s+(\w+\s+){0,3}(log|sign)\s*(in|on)\b",
        r"\b(locked|logged|kicked)\s+out\s+of\s+(my\s+)?account\b",
        rf"\baccount\s+{_W}?(locked|hacked|suspended|blocked|compromised)\b",
    ),
    *_rules(
        "login_problem",
        r"\b(could|can|would|will)\s+not\s+(log|sign)\s*(in|into|on)\b",
        rf"\b(password\s+reset|reset\s+password|verification\s+(code|email|link)|otp|two\s+factor|num\s*fa)\s+{_W}{{0,3}}(never|not|did\s+not|does\s+not|would\s+not|failed)\b",
        r"\b(login|log\s+in|sign\s+in)\s+(\w+\s+)?(does|did|would|will)\s+not\s+work\b",
        negation_ok=True,
    ),
]

for _rule in RULES:  # fail fast on typos in issue keys
    assert _rule.issue in ISSUES_BY_KEY, _rule.issue


@dataclass(frozen=True)
class IssueMatch:
    """An issue found by the rule engine, with the clause that triggered it."""

    issue: str
    department: str
    evidence: str
    matched_text: str


def _negated(prefix: str, window: int = 3) -> bool:
    """True if one of the last ``window`` words before a match is a negation."""
    words = [t for t in tokenize(prefix) if t.isalpha()]
    tail = words[-window:]
    if "only" in tail:  # "not only ... but also" keeps the meaning
        return False
    return any(t in NEGATIONS for t in tail)


_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")


def _clean(text: str) -> str:
    return expand_contractions(normalize(text))


class RuleBasedIssueExtractor:
    """Find issues with negation-aware regular expressions, clause by clause."""

    def __init__(self, rules: list[Rule] | None = None):
        self.rules = RULES if rules is None else rules

    def extract(self, text: str) -> list[IssueMatch]:
        """Return one :class:`IssueMatch` per issue found in ``text``.

        Rules run on each clause first (precise evidence), then on whole
        sentences, which catches patterns that span a contrast such as
        "marked as delivered but it is nowhere to be found".
        """
        found: dict[str, IssueMatch] = {}
        units = (split_clauses(text) or [text]) + [s for s in _SENTENCE_RE.split(text) if s.strip()]
        for unit in units:
            clean = _clean(unit)
            for rule in self.rules:
                if rule.issue in found:
                    continue
                if rule.exclude is not None and rule.exclude.search(clean):
                    continue
                for m in rule.pattern.finditer(clean):
                    if not rule.negation_ok and (
                        _negated(clean[: m.start()]) or _negated(m.group(0), window=99)
                    ):
                        continue
                    found[rule.issue] = IssueMatch(
                        issue=rule.issue,
                        department=ISSUES_BY_KEY[rule.issue].department,
                        evidence=unit.strip(),
                        matched_text=m.group(0),
                    )
                    break
        return list(found.values())

    def predict_keys(self, texts) -> list[list[str]]:
        """Issue keys per text (for evaluation alongside the ML models)."""
        return [[m.issue for m in self.extract(t)] for t in texts]


_KEYWORD_RES: dict[str, re.Pattern[str]] = {
    dept: re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True)) + r")\b")
    for dept, kws in DEPARTMENT_KEYWORDS.items()
}


def keyword_departments(text: str) -> list[str]:
    """Departments whose keywords appear in ``text`` (in taxonomy order)."""
    clean = _clean(text)
    return [dept for dept, pattern in _KEYWORD_RES.items() if pattern.search(clean)]
