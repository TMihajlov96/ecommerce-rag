import os
import random

from pathlib import Path
from dotenv import load_dotenv

from datasets import Dataset, load_dataset

from configs import AmazonReviewsConfig
from utils.saving import save_dataset
from utils.preprocessing import split_by_description, split_reviews_by_product, split_verified_purchases


load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN:
    print(f"Fetched token sucessfully.\nPreview: {HF_TOKEN[:5]}")
else: 
    raise ValueError("Token not found.")

def _stream_jsonl(data_file: str, cache_dir: str | None = None, hf_token: str | None = None):
    return load_dataset(
        "json",
        data_files=data_file,
        split="train",
        cache_dir=cache_dir,
        streaming=True,
        token=hf_token,
    )

def prepare_data(config_path: Path):
    cfg = AmazonReviewsConfig.from_yaml(config_path)

    cache_dir = cfg.dataset.cache_dir
    url = cfg.dataset.url
    subset = cfg.dataset.subset
    id_key =  cfg.dataset.id_key
    
    seed = cfg.sampler.seed
    n_samples= cfg.sampler.n_samples

    output_dir = cfg.results.output_dir

    meta_file = f"{url}/{cfg.dataset.metadata_endpoint}/meta_{subset}.jsonl"
    reviews_file = f"{url}/{cfg.dataset.reviews_endpoint}/{subset}.jsonl"

    print("Loading metadata.")
    meta_records = list(_stream_jsonl(meta_file, cache_dir, HF_TOKEN))

    #TODO: move sampling to a separate function
    if n_samples is not None:
        print(f"Sampling {n_samples} products.")
        rng = random.Random(seed)
        if n_samples < len(meta_records):
            meta_records = rng.sample(meta_records, n_samples)
        sampled_ids = {r[id_key] for r in meta_records}
        review_stream = _stream_jsonl(reviews_file, cache_dir, HF_TOKEN)
        review_records = [r for r in review_stream if r[id_key] in sampled_ids]
    else:
        print("No sampling found. Fetching the entire dataset.")
        review_records = list(_stream_jsonl(reviews_file, cache_dir, HF_TOKEN))

    if not review_records:
        raise ValueError("No reviews found for the selected products.")

    metadata = Dataset.from_list(meta_records)
    reviews = Dataset.from_list(review_records)

    raw_data_dir = Path(f"{output_dir}/raw_ds/")
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    save_dataset(metadata, raw_data_dir / "metadata")
    save_dataset(reviews, raw_data_dir / "reviews")

    # 2) cleaning
    metadata_kept, metadata_no_desc = split_by_description(metadata)
    reviews_verified, reviews_unverified = split_verified_purchases(reviews)
    reviews_kept, reviews_no_product = split_reviews_by_product(
        reviews_verified, metadata_kept, id_key=id_key
    )

    # sanity check: kept + removed must account for every raw row
    assert len(metadata_kept) + len(metadata_no_desc) == len(metadata)
    assert len(reviews_kept) + len(reviews_unverified) + len(reviews_no_product) == len(reviews)

    clean_data_dir = Path(f"{output_dir}/cleaned_ds/")
    clean_data_dir.mkdir(parents=True, exist_ok=True)
    # 3) kept
    save_dataset(metadata_kept, clean_data_dir / "kept" / "metadata")
    save_dataset(reviews_kept,clean_data_dir / "kept" / "reviews")

    # 4) removed

    save_dataset(metadata_no_desc, clean_data_dir / "removed" / "metadata_no_description")
    save_dataset(reviews_unverified, clean_data_dir / "removed" / "reviews_unverified")
    save_dataset(reviews_no_product, clean_data_dir / "removed" / "reviews_no_matching_product")

    print(f"Metadata: {len(metadata)} -> {len(metadata_kept)} kept, {len(metadata_no_desc)} removed")
    print(
        f"Reviews: {len(reviews)} -> {len(reviews_kept)} kept, "
        f"{len(reviews_unverified)} unverified, {len(reviews_no_product)} no matching product"
    )

    return metadata_kept, reviews_kept
 

if __name__ == "__main__": 
    
    config_path = Path("data/amazon_reviews_config.yaml")

    metadata, reviews = prepare_data(config_path)