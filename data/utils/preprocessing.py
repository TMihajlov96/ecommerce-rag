import random

from datasets import Dataset
from .data_loading_and_saving import split_dataset, stream_jsonl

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

#### Dataset sampling ####
def sample_from_dataset(cache_dir, id_key, seed, n_samples, reviews_file, meta_records):
    # get HuggingFace token
    import os
    HF_TOKEN = os.getenv("HF_TOKEN")

    if HF_TOKEN:
        print(f"Fetched token sucessfully.\nPreview: {HF_TOKEN[:5]}")
    else: 
        raise ValueError("Token not found.")

    # sample from dataset
    rng = random.Random(seed)
    if n_samples < len(meta_records):
        meta_records = rng.sample(meta_records, n_samples)
    sampled_ids = {r[id_key] for r in meta_records}
    review_stream = stream_jsonl(reviews_file, cache_dir, HF_TOKEN)
    review_records = [r for r in review_stream if r[id_key] in sampled_ids]
    return meta_records,review_records