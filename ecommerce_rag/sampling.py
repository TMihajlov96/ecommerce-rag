import random

from datasets import Dataset


def sample_products(metadata: Dataset, n_samples: int | None, seed: int) -> Dataset:
    """Sample products that have everything (price, image, reviews) first, then fill the rest at random.

    Args:
        metadata: Cleaned products with an `n_reviews` column.
        n_samples: Products to sample, None keeps all.
        seed: Random seed.
    """
    complete, rest = [], []
    for i, (price, image_url, n_reviews) in enumerate(
        zip(metadata["price"], metadata["image_url"], metadata["n_reviews"])
    ):
        (complete if price and image_url and n_reviews else rest).append(i)

    if n_samples is None or n_samples >= len(metadata):
        return metadata

    rng = random.Random(seed)
    chosen = rng.sample(complete, min(n_samples, len(complete)))
    chosen += rng.sample(rest, n_samples - len(chosen))
    return metadata.select(sorted(chosen))
