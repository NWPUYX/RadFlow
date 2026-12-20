"""Keep class anchors fixed while varying their exposure to SODA source blocks."""

import re

import numpy as np

from .class_sampling import ClassUniformCrops


def source_block(source_id):
    match = re.fullmatch(r"train:train_(\d+):observed", source_id)
    if match is None:
        raise ValueError(f"Expected a SODA training source ID, received {source_id}.")
    return int(match[1]) // 25


class SodaBlockAnchors(ClassUniformCrops):
    def __init__(self, rows, classes, slots, balance):
        super().__init__(rows, classes)
        self.slots = slots
        self.balance = balance
        self.by_block = []
        for members in self.images_by_class:
            groups = {}
            for index in members:
                block = source_block(rows[index]["id"])
                groups.setdefault(block, []).append(index)
            self.by_block.append(tuple(groups.values()))

    def choose(self, count, seed):
        if not 0 < self.slots <= count:
            raise ValueError("The SODA slot count must fit the source half of a paired batch.")
        class_rng = np.random.default_rng([seed, 71])
        slots = class_rng.choice(count, self.slots, replace=False)
        labels = class_rng.choice(self.classes, self.slots, replace=True)
        selected = {}
        for slot, label in zip(slots, labels, strict=True):
            rng = np.random.default_rng([seed, 71, int(slot)])
            if self.balance:
                blocks = self.by_block[label]
                members = blocks[rng.integers(len(blocks))]
            else:
                members = self.images_by_class[label]
            index = int(rng.choice(members))
            mask = self.rows[index]["label"].numpy()
            address = int(rng.choice(np.flatnonzero(mask.reshape(-1) == label)))
            y, x = divmod(address, mask.shape[-1])
            selected[int(slot)] = (index, y, x, int(label))
        return selected
