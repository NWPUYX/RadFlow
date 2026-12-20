"""Plan shuffled source coverage while retaining the original domain and anchor schedule."""

from collections import Counter

import numpy as np


def source_indices(draws, size, anchors, deck=None, deck_random=None):
    indices = draws.copy()
    occupied = {index for index, *_ in anchors.values()}
    for slot in range(len(indices)):
        if slot in anchors:
            indices[slot] = anchors[slot][0]
        elif deck is not None and len(occupied) < size:
            while True:
                if not deck:
                    deck.extend(deck_random.permutation(size).tolist())
                draw = deck.pop()
                if draw not in occupied:
                    indices[slot] = draw
                    occupied.add(draw)
                    break
    return indices


def training_source_schedule(training, sampling, schedule, cfg):
    batch = cfg["batch"] // 2
    seeds = {domain: j for j, domain in enumerate(training)}
    decks = {(domain, group): ([], np.random.default_rng([cfg["seed"], 89, seeds[domain], group]))
             for domain, groups in training.items() for group in range(len(groups))}
    exposure = {domain: {"control": Counter(), "coverage": Counter()} for domain in training}
    steps = []
    for step in range(1, cfg["steps"] + 1):
        domain = schedule[(step - 1) % len(schedule)]
        seed = cfg["seed"] * 100003 + step
        rng = np.random.default_rng(seed)
        group = int(rng.integers(len(training[domain])))
        rows = training[domain][group]
        anchor = sampling[domain][group].choose(batch, seed) if domain in sampling else {}
        random = rng.integers(len(rows), size=batch)
        control = source_indices(random, len(rows), anchor)
        draw = source_indices(random, len(rows), anchor, *decks[domain, group])
        steps.append(draw.tolist())
        for name, indices in (("control", control), ("coverage", draw)):
            exposure[domain][name].update(rows[i]["id"] for i in indices)
    audit = {domain: {arm: {"appearances": sum(counter.values()), "source_counts": dict(sorted(counter.items()))}
                      for arm, counter in values.items()} for domain, values in exposure.items()}
    return steps, audit
