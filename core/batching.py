"""Real-token normalization and zero-weight padding for collective alignment."""

def local_slots(batch, rank, *, world):
    assert 0 <= rank < world and 0 < len(batch) <= 16 and len(batch) == len(set(batch))
    width = (len(batch) + world - 1) // world
    padded = list(batch) + [None] * (world * width - len(batch))
    return padded[rank * width:(rank + 1) * width]


def slot_weight(real, world, denominator):
    assert denominator > 0
    return world / denominator if real else 0.
