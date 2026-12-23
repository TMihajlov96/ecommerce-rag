import os
import sys
import shutil
import argparse

from collections import Counter
from pathlib import Path
from loguru import logger
from datetime import datetime
from dotenv import load_dotenv

from datasets import load_dataset

from scripts.configs import AmazonReviewsConfig
from utils.preprocessing import clean_products, clean_reviews, sample_products

load_dotenv()


def prepare_data(args: argparse.Namespace):
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)

    cfg = AmazonReviewsConfig.from_yaml(args.config)
    ds_cfg = cfg.dataset

    output_dir = Path(args.results_path) / "data" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, output_dir / "config.yaml")
    logger.add(output_dir / "run.log", level=args.log_level)
    logger.info(f"Output directory: {output_dir}")

    # 1) load (not streamed: `datasets` keeps an Arrow copy in cache_dir and reuses it on the next run)
    hf = dict(split="train", cache_dir=ds_cfg.cache_dir, token=os.getenv("HF_TOKEN"))
    raw_metadata = load_dataset(
        "json", data_files=f"{ds_cfg.url}/{ds_cfg.metadata_endpoint}/meta_{ds_cfg.subset}.jsonl", **hf
    )
    raw_reviews = load_dataset(
        "json", data_files=f"{ds_cfg.url}/{ds_cfg.reviews_endpoint}/{ds_cfg.subset}.jsonl", **hf
    )

    # 2) metadata: clean, then keep English products with enough tokens
    metadata = clean_products(raw_metadata, cfg.text_filter.tokenizer, cfg.language_filter.min_confidence)
    min_tokens = cfg.text_filter.min_tokens
    metadata = metadata.filter(
        lambda english, n_tokens: [e and n >= min_tokens for e, n in zip(english, n_tokens)],
        input_columns=["is_english", "n_tokens"], batched=True, desc="Filtering products",
    ).remove_columns("is_english")

    # 3) reviews: verified, with text, of the products left
    reviews = clean_reviews(raw_reviews, set(metadata[ds_cfg.id_key]))

    # 4) sample: complete products (price, image, reviews) first, then the rest at random
    counts = Counter(reviews[ds_cfg.id_key])
    metadata = metadata.add_column("n_reviews", [counts[i] for i in metadata[ds_cfg.id_key]])
    sample, n_complete = sample_products(metadata, cfg.sampler.n_samples, cfg.sampler.seed)
    sample_ids = set(sample[ds_cfg.id_key])
    sample_reviews = reviews.filter(lambda ids: [i in sample_ids for i in ids],
                                    input_columns=ds_cfg.id_key, batched=True, desc="Reviews of the sample")

    # 5) save
    sample.to_parquet(str(output_dir / "metadata.parquet"))
    sample.select_columns([ds_cfg.id_key, "image_url"]).to_parquet(str(output_dir / "images.parquet"))
    sample_reviews.to_parquet(str(output_dir / "reviews.parquet"))

    n_too_long = sum(n > cfg.text_filter.max_tokens for n in sample["n_tokens"])
    logger.info(f"Products: {len(raw_metadata)} raw -> {len(metadata)} clean -> {len(sample)} sampled "
                f"({n_complete} complete, {n_too_long} over {cfg.text_filter.max_tokens} tokens)")
    logger.info(f"Reviews: {len(raw_reviews)} raw -> {len(reviews)} clean -> {len(sample_reviews)} sampled")
    return sample, sample_reviews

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
