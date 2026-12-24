import json
import math
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq
from chromadb import Collection
from chromadb.api import ClientAPI
from loguru import logger


def is_missing(value) -> bool:
    """Check if a value is empty: None, NaN, blank text, or an empty list or dict. 0 is not empty.

    Args:
        value: Value of one field.
    """
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip() in ("", "None")
    return value is None or value == [] or value == {}


def select_fields(row: dict, fields: list[str]) -> dict:
    """Pick fields from a row, with False for the empty ones.

    Args:
        row: Product or review.
        fields: Names of the fields to keep.
    """
    return {field: False if is_missing(row[field]) else row[field] for field in fields}


def product_metadata(row: dict, fields: list[str]) -> dict:
    """Build the metadata of a product. Chroma does not store dicts, so each detail gets its own field.

    Args:
        row: Product, with `details` as a JSON string.
        fields: Names of the fields to keep, besides the details.
    """
    details = {
        f"details.{key}": value if isinstance(value, (str, int, float)) else json.dumps(value, ensure_ascii=False)
        for key, value in json.loads(row["details"] or "{}").items() if not is_missing(value)
    }
    return select_fields(row, fields) | details


def review_metadata(row: dict, fields: list[str]) -> dict:
    """Build the metadata of a review.

    Args:
        row: Review, with `images` as a list of dicts.
        fields: Names of the fields to keep, besides the image links.
    """
    image_urls = [image["large_image_url"] for image in row["images"] or [] if image["large_image_url"]]
    return select_fields(row, fields) | {"image_urls": image_urls or False}


def delete_collections(client: ClientAPI, names: list[str], overwrite: bool) -> None:
    """Make room for new collections. Runs are never mixed, because review IDs are row positions.

    Args:
        client: Chroma client.
        names: Collections about to be created.
        overwrite: Delete the ones that exist. If False, existing collections are an error.
    """
    existing = [collection.name for collection in client.list_collections() if collection.name in names]
    if existing and not overwrite:
        raise ValueError(f"Collections {existing} already exist: pass --overwrite to replace them")
    for name in existing:
        client.delete_collection(name)
        logger.warning(f"{name}: old collection deleted")


def upload(collection: Collection, path: Path, id_key: str, to_metadata: Callable, batch_size: int) -> None:
    """Upload encoded rows to an empty collection.

    Args:
        collection: Collection to fill.
        path: Parquet file with `text` and `embedding` columns.
        id_key: Column with the unique ID of each row.
        to_metadata: Function that turns a row into its metadata.
        batch_size: Rows uploaded at once.
    """
    parquet = pq.ParquetFile(path)
    n_rows = parquet.metadata.num_rows
    for batch in parquet.iter_batches(batch_size):
        rows = batch.drop_columns(["embedding"]).to_pylist()
        collection.add(
            ids=[str(row[id_key]) for row in rows],
            embeddings=batch["embedding"].flatten().to_numpy().reshape(len(rows), -1),
            documents=[row["text"] for row in rows],
            metadatas=[to_metadata(row) for row in rows],
        )
        logger.info(f"{collection.name}: {collection.count()}/{n_rows}")

    if collection.count() != n_rows:
        raise RuntimeError(f"{collection.name}: {collection.count()} records uploaded, {n_rows} in {path}")
