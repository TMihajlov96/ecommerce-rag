import argparse
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from ecommerce_rag.config import PreparationConfig, read_config, save_config
from ecommerce_rag.loading import load_raw_data
from ecommerce_rag.preprocessing import clean_products, clean_reviews, filter_products
from ecommerce_rag.sampling import sample_products
from ecommerce_rag.utils import setup_logging, timestamp


def main(args: argparse.Namespace) -> None:
    load_dotenv()
    cfg = read_config(args.config, PreparationConfig)
    id_key = cfg.dataset.id_key

    output_dir = args.output_dir or cfg.results.output_dir / timestamp()
    output_dir.mkdir(parents=True, exist_ok=False)
    save_config(cfg, output_dir / "config.yaml")
    setup_logging(output_dir / "run.log")
    logger.info(f"Output directory: {output_dir}")

    # 1) load
    raw_metadata, raw_reviews = load_raw_data(cfg.dataset)

    # 2) products: clean, then keep English ones with enough words
    metadata = clean_products(raw_metadata, cfg.language_filter.min_confidence)
    metadata = filter_products(metadata, cfg.text_filter.min_words)

    # 3) reviews: verified, with text, of the products left
    reviews = clean_reviews(raw_reviews, set(metadata[id_key]))

    # 4) sample: complete products (price, image, reviews) first, then the rest at random
    counts = Counter(reviews[id_key])
    metadata = metadata.add_column("n_reviews", [counts[i] for i in metadata[id_key]])
    sample = sample_products(metadata, cfg.sampler.n_samples, cfg.sampler.seed)
    sample_ids = set(sample[id_key])
    sample_reviews = reviews.filter(lambda ids: [i in sample_ids for i in ids],
                                    input_columns=id_key, batched=True, desc="Reviews of the sample")
    # reviews have no unique ID in the source data: the row position in reviews.parquet is the ID
    sample_reviews = sample_reviews.add_column("review_id", list(range(len(sample_reviews))))

    # 5) save
    sample.to_parquet(str(output_dir / "metadata.parquet"))
    sample.select_columns([id_key, "image_url"]).to_parquet(str(output_dir / "images.parquet"))
    sample_reviews.to_parquet(str(output_dir / "reviews.parquet"))

    logger.info(f"Products: {len(raw_metadata)} raw -> {len(metadata)} clean -> {len(sample)} sampled")
    logger.info(f"Reviews: {len(raw_reviews)} raw -> {len(reviews)} clean -> {len(sample_reviews)} sampled")
    logger.success(f"Done -> {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Amazon product metadata and reviews for RAG.")
    parser.add_argument("-c", "--config", type=Path, required=True, help="Path to the preparation config YAML.")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="Folder for this run. Default: a timestamped folder in the config's results.output_dir.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
