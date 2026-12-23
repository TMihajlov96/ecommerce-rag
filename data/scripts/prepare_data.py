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

from data.scripts.configs import AmazonReviewsConfig
from data.utils.preprocessing import clean_products, clean_reviews, sample_products

load_dotenv()


def prepare_data(args: argparse.Namespace):
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    cfg = AmazonReviewsConfig.from_yaml(args.config)
    ds_cfg = cfg.dataset

    output_dir = Path(cfg.results.output_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, output_dir / "config.yaml")
    logger.add(output_dir / "run.log", level="INFO")
    logger.info(f"Output directory: {output_dir}")

    # 1) load (not streamed: `datasets` keeps an Arrow copy in cache_dir and reuses it on the next run)
    hf = dict(split="train", cache_dir=ds_cfg.cache_dir, token=os.getenv("HF_TOKEN"))
    raw_metadata = load_dataset(
        "json", data_files=f"{ds_cfg.url}/{ds_cfg.metadata_endpoint}/meta_{ds_cfg.subset}.jsonl", **hf
    )
    raw_reviews = load_dataset(
        "json", data_files=f"{ds_cfg.url}/{ds_cfg.reviews_endpoint}/{ds_cfg.subset}.jsonl", **hf
    )

    # 2) metadata: clean, then keep English products with enough words
    metadata = clean_products(raw_metadata.select(range(100)), cfg.language_filter.min_confidence)
    min_words = cfg.text_filter.min_words
    metadata = metadata.filter(
        lambda english, texts: [e and len(t.split()) >= min_words for e, t in zip(english, texts)],
        input_columns=["is_english", "text"], batched=True, desc="Filtering products",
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
    # reviews have no unique ID in the source data: the row position in reviews.parquet is the ID
    sample_reviews = sample_reviews.add_column("review_id", list(range(len(sample_reviews))))

    # 5) save
    sample.to_parquet(str(output_dir / "metadata.parquet"))
    sample.select_columns([ds_cfg.id_key, "image_url"]).to_parquet(str(output_dir / "images.parquet"))
    sample_reviews.to_parquet(str(output_dir / "reviews.parquet"))

    logger.info(f"Products: {len(raw_metadata)} raw -> {len(metadata)} clean -> {len(sample)} sampled")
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
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()
    metadata, reviews = prepare_data(args)
