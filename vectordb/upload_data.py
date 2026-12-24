import sys
import argparse
from pathlib import Path
from typing import Callable

import chromadb
import pyarrow.parquet as pq
import yaml
from loguru import logger

from vectordb.scripts.config import ChromaConfig
from vectordb.utils.metadata import product_metadata, review_metadata

def upload(client, name: str, path: Path, id_key: str, to_metadata: Callable[[dict], dict],
           space: str, collection_metadata: dict) -> None:
    """Upload one parquet file to a new collection, batch by batch."""
    # embedding_function=None: queries must pass query_embeddings encoded with the same model
    collection = client.create_collection(
        name=name, configuration={"hnsw": {"space": space}}, metadata=collection_metadata, embedding_function=None,
    )
    parquet = pq.ParquetFile(path)
    n_rows = parquet.metadata.num_rows

    for batch in parquet.iter_batches(batch_size=client.get_max_batch_size()):
        embeddings = batch.column("embedding")
        rows = batch.drop_columns(["embedding"]).to_pylist()
        collection.add(
            ids=[str(row[id_key]) for row in rows],
            embeddings=embeddings.flatten().to_numpy().reshape(len(rows), -1),
            documents=[row["text"] for row in rows],
            metadatas=[to_metadata(row) for row in rows],
        )
        logger.info(f"{name}: {collection.count()}/{n_rows}")

    if collection.count() != n_rows:
        raise RuntimeError(f"{name}: {collection.count()} records in the collection, {n_rows} in {path}")


def main(args: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    cfg = ChromaConfig.from_yaml(args.config)
    run_dir = Path(args.embeddings_dir)
    for file in ("metadata.parquet", "reviews.parquet", "config.yaml"):
        if not (run_dir / file).exists():
            raise FileNotFoundError(f"No {file} in {run_dir}: pass an encode_data run folder")
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        model_name = yaml.safe_load(f)["encoder"]["model_name"]

    client = chromadb.PersistentClient(path=cfg.persist_dir)
    names = (cfg.products_collection, cfg.reviews_collection)
    existing = [c.name for c in client.list_collections() if c.name in names]
    # always start from empty collections: review IDs are row positions, so runs must not be mixed
    if existing and not args.overwrite:
        raise SystemExit(f"Collections {existing} already exist in {cfg.persist_dir}: pass --overwrite to replace them")
    for name in existing:
        client.delete_collection(name)
        logger.warning(f"{name}: old collection deleted")

    collection_metadata = {"embedding_model": model_name, "source_data": run_dir.name}
    upload(client, cfg.products_collection, run_dir / "metadata.parquet", "parent_asin", product_metadata,
           cfg.space, collection_metadata)
    upload(client, cfg.reviews_collection, run_dir / "reviews.parquet", "review_id", review_metadata,
           cfg.space, collection_metadata)
    logger.success(f"Done -> {cfg.persist_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload product and review embeddings to ChromaDB.")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to Chroma config YAML.")
    parser.add_argument("-e", "--embeddings-dir", type=str, required=True,
                        help="encode_data run folder to upload, e.g. results/embeddings/2026-12-23_15-37-00_BAAI__bge-m3.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the collections if they already exist.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
