"""Binary relevance, complete candidate lists and deterministic tie breaking."""

from collections import defaultdict
from itertools import islice
from math import log2

DISCOUNT = [1 / log2(i + 2) for i in range(10)]


def ideal(n):
    return sum(DISCOUNT[:n])


def metrics(pred, truth):
    if not truth or len(set(truth)) != len(truth) or len(pred) != len(set(pred)):
        raise ValueError("Expected distinct predictions and nonempty distinct truth")
    hits = [pred.index(t) for t in truth if t in pred[:100]]
    dcg = sum(DISCOUNT[i] for i in hits if i < 10)
    return (
        dcg / ideal(len(truth)),
        int(dcg > 0),
        len(hits) / len(truth),
        ideal(len(hits)) / ideal(len(truth)),
    )


def loss(target, pred, known, available, eligible):
    if target not in known:
        return "unseen"
    if target not in eligible:
        return "off" if available.get(target) == "0" else "unknown"
    if target not in pred:
        return "below100"
    return "hit" if pred.index(target) < 10 else "rank11_100"


def allowed(policy, flag):
    if policy == "all":
        return True
    if policy == "strict":
        return flag == "1"
    if policy in ("weekly", "daily"):
        return flag != "0"
    raise ValueError(policy)


class Baselines:
    def __init__(self, eligible, category, pop7, pop28, edges):
        self.eligible = eligible
        self.category = category
        self.by_cat = defaultdict(list)
        self.edges = edges
        # The prior contributes one pseudo-transition in total. With at
        # least two items, every observed edge outranks every zero edge.
        self.key = lambda i: (-pop7.get(i, 0), -pop28.get(i, 0), i)
        self.order = sorted(eligible, key=self.key)
        for i in self.order:
            if i in category and len(self.by_cat[category[i]]) < 101:
                self.by_cat[category[i]].append(i)

    def recommend(self, model, a, k=100):
        if model == "B0":
            local = ()
        elif model == "B1":
            local = self.by_cat.get(self.category.get(a), ())
        elif model == "B2":
            counts = self.edges.get(a, {})
            local = sorted(
                (i for i in counts if i in self.eligible),
                key=lambda i: (-counts[i], *self.key(i)),
            )
        else:
            raise ValueError(model)
        if not local:
            return (
                self.order[:k]
                if a not in self.order[:k]
                else [i for i in self.order[: k + 1] if i != a]
            )
        head = [i for i in local[: k + 1] if i != a][:k]
        if len(head) == k:
            return head
        seen = set(head)
        seen.add(a)
        return head + list(
            islice((i for i in self.order if i not in seen), k - len(head))
        )
