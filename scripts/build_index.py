import argparse
from functools import partial
from pathlib import Path

import chromadb
from loguru import logger

from ecommerce_rag.config import EncodingConfig, IndexingConfig, read_config
from ecommerce_rag.utils import setup_logging
from ecommerce_rag.vectorstore import delete_collections, product_metadata, review_metadata, upload


def main(args: argparse.Namespace) -> None:
    cfg = read_config(args.config, IndexingConfig)
    encoder = read_config(cfg.encoding_dir / "config.yaml", EncodingConfig).encoder
    to_product = partial(product_metadata, fields=cfg.metadata.product_fields)
    to_review = partial(review_metadata, fields=cfg.metadata.review_fields)
    sources = (
        (cfg.chroma.products_collection, cfg.encoding_dir / "metadata.parquet", "parent_asin", to_product),
        (cfg.chroma.reviews_collection, cfg.encoding_dir / "reviews.parquet", "review_id", to_review),
    )
    # check before any collection is deleted
    for _, path, _, _ in sources:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: encoding_dir must be a finished encode.py run")
    setup_logging(cfg.encoding_dir / "index.log")
    logger.info(f"Uploading {cfg.encoding_dir} -> {cfg.chroma.persist_dir}")

    client = chromadb.PersistentClient(path=cfg.chroma.persist_dir)
    delete_collections(client, [name for name, *_ in sources], args.overwrite)
    for name, path, id_key, to_metadata in sources:
        collection = client.create_collection(
            name=name,
            configuration={"hnsw": {"space": cfg.chroma.space}},
            metadata={"embedding_model": encoder.model_name, "source_data": cfg.encoding_dir.name},
            embedding_function=None,  # queries must be encoded with the same model
        )
        upload(collection, path, id_key, to_metadata, client.get_max_batch_size())

    logger.success(f"Done -> {cfg.chroma.persist_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload encoded products and reviews to Chroma.")
    parser.add_argument("-c", "--config", type=Path, required=True, help="Path to the indexing config YAML.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the collections if they already exist.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
