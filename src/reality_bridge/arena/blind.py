"""Blind randomized A/B protocol for policy arenas.

Policies are assigned anonymous labels P0..Pn-1 by a seeded shuffle. `collect` runs each policy through
the label map and stores its outcomes under the label; names are attached only in `analyze`. The
collector still calls the outcome function with the name, so this is label-keyed bookkeeping, not
information hiding from the code that runs rollouts.
Rollouts are automated, so this blinds the analysis (no label-driven choices), not a human rater.
Pairwise results on the same target give Elo matches (win, loss, or 0.5 draw) and McNemar counts.
"""
import numpy as np

from .metrics import bootstrap_success_ci, elo_ratings, mcnemar_exact, wilson_ci


def assign_labels(names, seed):
    """Seeded shuffle: {label: name} with labels P0..P{n-1}. The caller keeps the map until analyze."""
    order = np.random.default_rng(seed).permutation(len(names))
    return {"P%d" % i: names[j] for i, j in enumerate(order)}


def collect(mapping, outcome_fn):
    """Per-target outcomes {label: bool array}. outcome_fn(name) -> bool array; results are keyed by label."""
    return {label: np.asarray(outcome_fn(name), dtype=bool) for label, name in sorted(mapping.items())}


def pairwise(outcomes):
    """(label_a, label_b, a_only, b_only, both_or_neither) for each unordered pair of labels."""
    labels = sorted(outcomes)
    rows = []
    for i, la in enumerate(labels):
        for lb in labels[i + 1 :]:
            a, b = outcomes[la], outcomes[lb]
            rows.append((la, lb, int(np.sum(a & ~b)), int(np.sum(b & ~a)), int(np.sum(a == b))))
    return rows


def matches(outcomes):
    """Elo matches (label_a, label_b, score_a): one per target per pair; success beats failure, equal is 0.5."""
    out = []
    labels = sorted(outcomes)
    for i, la in enumerate(labels):
        for lb in labels[i + 1 :]:
            for ka, kb in zip(outcomes[la], outcomes[lb]):
                out.append((la, lb, 0.5 if ka == kb else float(ka)))
    return out


def analyze(outcomes, mapping, n_boot=200, seed=0):
    """Unblind. Returns ({name: stats}, [(name_a, name_b, a_only, b_only, p)]).

    stats: k, n, wilson (95%), boot (percentile 95% on the rate), elo (rating, lo, hi; Bradley-Terry,
    bootstrap over matches, which treats the pairs on one target as independent: CIs are optimistic).
    """
    ratings = elo_ratings(matches(outcomes), n_boot=n_boot, seed=seed)
    per = {}
    for label, o in outcomes.items():
        k, n = int(o.sum()), len(o)
        per[mapping[label]] = {
            "k": k,
            "n": n,
            "wilson": wilson_ci(k, n),
            "boot": bootstrap_success_ci(o, seed=seed)[1:],
            "elo": ratings[label],
        }
    pairs = [
        (mapping[la], mapping[lb], a_only, b_only, mcnemar_exact(a_only, b_only))
        for la, lb, a_only, b_only, _ in pairwise(outcomes)
    ]
    return per, pairs
