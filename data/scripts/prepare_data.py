import os
import sys
import json
import argparse

from pathlib import Path
from loguru import logger
from datetime import datetime
from dotenv import load_dotenv

from datasets import Dataset

from scripts.configs import AmazonReviewsConfig
from utils.data_loading_and_saving import save_dataset, stream_jsonl
from utils.preprocessing import (
    clean_metadata_markup,
    non_english_examples,
    sample_from_dataset,
    split_by_description_or_features,
    split_english_products,
    split_verified_purchases,
)

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN:
    print(f"Fetched token sucessfully.\nPreview: {HF_TOKEN[:5]}")
else: 
    raise ValueError("Token not found.")

def prepare_data(args: argparse.Namespace):
    # Set up logging
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)
    logger.info(f"Log level set to: {args.log_level}")

    dt = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Fetch information from config

    cfg = AmazonReviewsConfig.from_yaml(args.config)

    cache_dir = cfg.dataset.cache_dir
    url = cfg.dataset.url
    subset = cfg.dataset.subset
    id_key =  cfg.dataset.id_key
    
    seed = cfg.sampler.seed
    n_samples= cfg.sampler.n_samples

    output_dir = Path(args.results_path) / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Set output directory to: {output_dir}")
    logger.opt(raw=True).warning("Do you want to proceed? [y/N]: ")

    choice = input().strip().lower()

    if choice in ("y", "yes"):
        logger.success("Proceeding with execution...")
    else:
        logger.error("Operation aborted by user.")
        sys.exit(0)

    meta_file = f"{url}/{cfg.dataset.metadata_endpoint}/meta_{subset}.jsonl"
    reviews_file = f"{url}/{cfg.dataset.reviews_endpoint}/{subset}.jsonl"

    logger.info(f"Loading metadata from {meta_file}")
    meta_records = list(stream_jsonl(meta_file, cache_dir, HF_TOKEN))

    if n_samples is not None:
        logger.info(f"Sampling {n_samples} products.")
        meta_records, review_records = sample_from_dataset(cache_dir, id_key, seed, n_samples, reviews_file, meta_records)
    else:
        logger.info("No sampling found. Fetching the entire dataset.")
        review_records = list(stream_jsonl(reviews_file, cache_dir, HF_TOKEN))

    if not review_records:
        raise ValueError("No reviews found for the selected products.")

    logger.info("Compiling raw metada and reviews datasets.")
    metadata = Dataset.from_list(meta_records)
    reviews = Dataset.from_list(review_records)

    raw_data_dir = Path(f"{output_dir}/{dt}_raw_ds/")
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving raw datasets to {raw_data_dir}")

    save_dataset(metadata, raw_data_dir / "metadata")
    save_dataset(reviews, raw_data_dir / "reviews")

    logger.info("Starting dataset cleaning.")

    # 2) cleaning
    # metadata: drop products with neither description nor features, drop non-English products,
    # then strip CSS/HTML from the products that remain
    metadata_with_text, metadata_no_text = split_by_description_or_features(metadata)
    metadata_english, metadata_non_english = split_english_products(
        metadata_with_text, cfg.language_filter.min_confidence
    )
    metadata_kept = clean_metadata_markup(metadata_english)

    # reviews: drop unverified purchases
    reviews_kept, reviews_unverified = split_verified_purchases(reviews)

    # sanity check: kept + removed must account for every raw row
    assert len(metadata_kept) + len(metadata_no_text) + len(metadata_non_english) == len(metadata)
    assert len(reviews_kept) + len(reviews_unverified) == len(reviews)

    clean_data_dir = Path(f"{output_dir}/{dt}_cleaned_ds/")
    clean_data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving cleaned metadata and reviews to {clean_data_dir}.")
    # 3) kept
    save_dataset(metadata_kept, clean_data_dir / "kept" / "metadata")
    save_dataset(reviews_kept,clean_data_dir / "kept" / "reviews")

    # 4) removed
    save_dataset(metadata_no_text, clean_data_dir / "removed" / "metadata_no_description_or_features")
    save_dataset(metadata_non_english, clean_data_dir / "removed" / "metadata_non_english")
    save_dataset(reviews_unverified, clean_data_dir / "removed" / "reviews_unverified")

    # 5) sample of products classified as non-English, for manual inspection
    examples = non_english_examples(metadata_non_english, cfg.language_filter.n_examples, id_key=id_key)
    examples_path = clean_data_dir / "removed" / "non_english_examples.json"
    with open(examples_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved non-English examples -> {examples_path}")

    logger.info(
        f"Metadata: {len(metadata)} -> {len(metadata_kept)} kept, "
        f"{len(metadata_no_text)} no description or features, {len(metadata_non_english)} non-English"
    )
    logger.info(
        f"Reviews: {len(reviews)} -> {len(reviews_kept)} kept, {len(reviews_unverified)} unverified"
    )

    return metadata_kept, reviews_kept

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Amazon Fashion reviews and metadata for RAG."
    )
    parser.add_argument(
        "-c", 
        "--config", 
        type=str, 
        required=True, 
        help="Path to config YAML."
    )
    parser.add_argument(
        "-r", 
        "--results-path", 
        type=str, 
        default="./results", 
        help="Local results directory."
    )
    parser.add_argument(
        "--log-level", 
        type=str.upper,
        default="INFO",
        choices=["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )
    return parser.parse_args()

if __name__ == "__main__": 
    
    args = parse_args()
    metadata, reviews = prepare_data(args)