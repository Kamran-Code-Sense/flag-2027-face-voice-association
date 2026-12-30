"""P x K balanced batches: P speakers, K rows of each."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from typing import Any


class BalancedBatchSampler:
    """Yields batches of ``p_classes`` distinct classes with ``k_samples`` rows each, drawn without replacement.

    A class with fewer than K rows contributes each of its rows once. With ``class_groups`` (a group for every class,
    for example its gender), each batch draws all its classes from one group, chosen in proportion to the group's rows.
    One epoch is ``num_batches`` batches, by default ceil(len(labels) / (P * K)).
    """

    def __init__(
        self,
        labels: Sequence[Any],
        p_classes: int,
        k_samples: int,
        num_batches: int | None = None,
        seed: int | None = None,
        class_groups: Mapping[Any, Any] | None = None,
    ) -> None:
        if len(labels) == 0:
            raise ValueError("labels cannot be empty.")
        if p_classes < 2 or k_samples < 2:
            raise ValueError("p_classes and k_samples must be at least 2.")
        self.p_classes, self.k_samples = int(p_classes), int(k_samples)
        self.rng = random.Random(seed)
        self.class_to_indices: dict[Any, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            self.class_to_indices[label].append(idx)
        self.unique_classes: list[Any] = sorted(self.class_to_indices.keys(), key=str)
        if len(self.unique_classes) < 2:
            raise ValueError("At least 2 distinct classes are required.")
        if self.p_classes > len(self.unique_classes):
            raise ValueError(f"p_classes ({self.p_classes}) exceeds the {len(self.unique_classes)} classes.")
        self.group_classes: dict[Any, list[Any]] | None = None
        if class_groups is not None:
            members: dict[Any, list[Any]] = defaultdict(list)
            for c in self.unique_classes:
                members[class_groups[c]].append(c)
            if any(len(cs) < 2 for cs in members.values()):
                raise ValueError("Every class group needs at least 2 classes.")
            self.group_classes = dict(members)
            self.group_names = sorted(members, key=str)
            self.group_weights = [sum(len(self.class_to_indices[c]) for c in members[g]) for g in self.group_names]
        batch_size = self.p_classes * self.k_samples
        self.num_batches = int(num_batches) if num_batches is not None else max(1, math.ceil(len(labels) / batch_size))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            pool = self.unique_classes
            if self.group_classes is not None:
                group = self.rng.choices(self.group_names, weights=self.group_weights)[0]
                pool = self.group_classes[group]
            chosen = self.rng.sample(pool, min(self.p_classes, len(pool)))
            batch: list[int] = []
            for c in chosen:
                indices = self.class_to_indices[c]
                batch.extend(self.rng.sample(indices, min(self.k_samples, len(indices))))
            yield batch
