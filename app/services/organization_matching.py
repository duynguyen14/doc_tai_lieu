"""Name matching that discounts shared embassy boilerplate and preserves locations."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher

_PHRASES = {
    "tong lanh su quan": "consulate general",
    "lanh su quan": "consulate",
    "dai su quan": "embassy",
    "viet nam": "vietnam",
    "tp ho chi minh": "hochiminh",
    "ho chi minh city": "hochiminh",
    "ho chi minh": "hochiminh",
    "hcmc": "hochiminh",
    "tphcm": "hochiminh",
    "ha noi": "hanoi",
    "da nang": "danang",
    "dsq": "embassy",
    "tlsq": "consulate general",
}
_STOP = frozenset(
    (
        "the of in to at tai viet nam vietnam cong hoa republic kingdom "
        "vuong quoc nuoc nha state federal federative federation lien bang"
    ).split()
)


def organization_tokens(normalized):
    value = normalized.replace("đ", "d")
    for source, target in _PHRASES.items():
        value = re.sub(r"\b" + re.escape(source) + r"\b", target, value)
    return frozenset(token for token in value.split() if token not in _STOP)


def organization_weights(aliases):
    sets = [organization_tokens(alias) for alias in aliases]
    counts = Counter(token for tokens in sets for token in tokens)
    return {token: 1 + math.log((1 + len(sets)) / (1 + count)) for token, count in counts.items()}


def _token_similarity(token, other):
    if token == other:
        return 1.0
    if min(len(token), len(other)) < 4:
        return 0.0
    score = SequenceMatcher(None, token, other, autojunk=False).ratio()
    collapsed = re.sub(r"(.)\1+", r"\1", token)
    collapsed_other = re.sub(r"(.)\1+", r"\1", other)
    if collapsed == collapsed_other and len(collapsed) >= 4:
        score = max(score, 0.93)
    return score


def organization_similarity(left, right, weights):
    a, b = organization_tokens(left), organization_tokens(right)
    if not a or not b:
        return 0.0

    def kind(tokens):
        return "consulate" if "consulate" in tokens else "embassy" if "embassy" in tokens else None

    if kind(a) and kind(b) and kind(a) != kind(b):
        return 0.0
    locations = {"hochiminh", "danang", "hanoi", "beijing", "bangkok"}
    if a & locations and b & locations and not a & b & locations:
        return 0.0
    if not (a & locations and b & locations):
        a, b = a - locations, b - locations
    if not a or not b:
        return 0.0

    def coverage(source, target):
        matched = 0.0
        for token in source:
            best = max(_token_similarity(token, other) for other in target)
            if best >= 0.9:
                matched += weights.get(token, 1) * best
        return matched / sum(weights.get(token, 1) for token in source)

    return round(100 * min(coverage(a, b), coverage(b, a)), 2)
