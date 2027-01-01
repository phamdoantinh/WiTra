"""Variable-length input that contains only the detected APs of each fingerprint.

Every sample is packed as [length, 2]: normalized RSSI and AP column index.
Batches group samples of similar length; padding has index -1 and is masked in
attention. During training, the token of each detected AP is deleted with a fixed
probability, so a masked AP cannot be distinguished from an undetected one. In
configuration C, a masked AP keeps its token with value zero instead.
"""
import math

import numpy as np
import torch
from torch.utils.data import Sampler
from torch.utils.data._utils.collate import default_collate


def pack(features, detected, training, ap_masking, noise_std, drop_rate, generator):
    keep = torch.from_numpy(detected)
    if training:
        noise = torch.randn(features.shape, generator=generator) * noise_std
        mask = torch.rand(features.shape, generator=generator) < drop_rate
        active = features > 0
        features = (features + noise * active).clamp(0, 1)
        if ap_masking == "remove":
            keep = keep & ~mask
        else:
            features[mask & active] = 0
    ids = torch.nonzero(keep).flatten()
    return torch.stack((features[ids], ids.float()), dim=-1)


class LengthBuckets(Sampler):
    """Batches of similar length: shuffled windows of 50 batches, sorted inside each window."""
    def __init__(self, lengths, batch_size, seed, training):
        self.lengths, self.batch_size, self.seed, self.training, self.epoch = lengths, batch_size, seed, training, 0

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.lengths)
        order = torch.randperm(n, generator=generator).tolist() if self.training else list(range(n))
        window = self.batch_size * 50 if self.training else n
        batches = []
        for start in range(0, n, window):
            group = sorted(order[start:start + window], key=lambda i: self.lengths[i])
            batches.extend(group[i:i + self.batch_size] for i in range(0, len(group), self.batch_size))
        if self.training:
            batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
        yield from batches


def collate(rows):
    longest = max(len(row["features"]) for row in rows)
    packed = torch.zeros(len(rows), longest, 2, dtype=torch.float32)
    packed[:, :, 1] = -1
    for i, row in enumerate(rows):
        packed[i, :len(row["features"])] = row["features"]
    batch = default_collate([{k: v for k, v in row.items() if k != "features"} for row in rows])
    batch["features"] = packed
    return batch


def sort_by_length(data):
    """Evaluation order: the same permutation for every array."""
    order = np.argsort(data["detected"].sum(1), kind="stable")
    return {key: value[order] for key, value in data.items()}
