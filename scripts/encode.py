import argparse
from pathlib import Path

import pyarrow.parquet as pq
from loguru import logger

from ecommerce_rag.config import EncodingConfig, read_config, save_config
from ecommerce_rag.encoding import add_embeddings, count_truncated, encode_texts, load_encoder
from ecommerce_rag.utils import setup_logging, timestamp


def main(args: argparse.Namespace) -> None:
    cfg = read_config(args.config, EncodingConfig)

    output_dir = args.output_dir or cfg.results.output_dir / timestamp()
    output_dir.mkdir(parents=True, exist_ok=False)
    save_config(cfg, output_dir / "config.yaml")
    setup_logging(output_dir / "run.log")
    logger.info(f"Encoding {cfg.preparation_dir} -> {output_dir}")

    encoder = load_encoder(cfg.encoder)
    for name in ("metadata", "reviews"):
        table = pq.read_table(cfg.preparation_dir / f"{name}.parquet")
        texts = table["text"].to_pylist()
        logger.info(f"{name}: {len(texts)} texts, {count_truncated(encoder, texts)} get truncated")
        embeddings = encode_texts(encoder, texts, cfg.encoder)
        pq.write_table(add_embeddings(table, embeddings), output_dir / f"{name}.parquet")

    logger.success(f"Done -> {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode prepared products and reviews.")
    parser.add_argument("-c", "--config", type=Path, required=True, help="Path to the encoding config YAML.")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="Folder for this run. Default: a timestamped folder in the config's results.output_dir.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
