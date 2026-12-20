"""Choose semantic crop anchors without changing the augmentation stream."""

import numpy as np


class ClassUniformCrops:
    def __init__(self, rows, classes):
        self.rows = rows
        self.images_by_class = [[] for _ in range(classes)]
        for index, row in enumerate(rows):
            counts = np.bincount(row["label"].numpy().reshape(-1), minlength=classes)
            for label in np.flatnonzero(counts[:classes]):
                self.images_by_class[label].append(index)
        self.classes = [label for label, members in enumerate(self.images_by_class) if members]
        if not self.classes:
            raise ValueError("Class-uniform crops require at least one annotated training class.")

    def anchors(self, batch, fraction, rng):
        result = {}
        for group in np.array_split(np.arange(batch), 4):
            for slot in rng.choice(group, size=round(len(group) * fraction), replace=False):
                label = int(rng.choice(self.classes))
                index = int(rng.choice(self.images_by_class[label]))
                target = self.rows[index]["label"].numpy()
                address = int(rng.choice(np.flatnonzero(target.reshape(-1) == label)))
                y, x = divmod(address, target.shape[-1])
                result[int(slot)] = (index, y, x)
        return result
