from datasets import Dataset
from .saving import split_dataset

def _is_verified(values):
    return [v is True for v in values]


def _has_description(values):
    return [bool(d) and any(s.strip() for s in d) for d in values]


def split_verified_purchases(reviews: Dataset, num_proc: int | None = None):
    return split_dataset(reviews, _is_verified, "verified_purchase",
                         "Verified purchases", num_proc)


def split_by_description(metadata: Dataset, num_proc: int | None = None):
    return split_dataset(metadata, _has_description, "description",
                         "Products with description", num_proc)


def split_reviews_by_product(
    reviews: Dataset, metadata: Dataset,
    id_key: str = "parent_asin", num_proc: int | None = None,
):
    kept_ids = set(metadata[id_key])
    return split_dataset(
        reviews, lambda ids: [i in kept_ids for i in ids], id_key,
        "Reviews with matching product", num_proc,
    )    