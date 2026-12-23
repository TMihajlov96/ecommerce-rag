import sys
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from datasets import Dataset
from loguru import logger
from sentence_transformers import SentenceTransformer

from vectordb.scripts.config import EncodeDataConfig


def main(args: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    cfg = EncodeDataConfig.from_yaml(args.config)
    enc = cfg.encoder
    data_dir = Path(args.data_dir)
    if not (data_dir / "metadata.parquet").exists():
        raise FileNotFoundError(f"No metadata.parquet in {data_dir}: pass a prepare_data run folder")

    out_dir = Path(cfg.output_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{enc.model_name.replace('/', '__')}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # copy the config with the data folder actually used, so the run folder records its input
    with open(args.config, encoding="utf-8") as f:
        run_cfg = yaml.safe_load(f)
    run_cfg["data"] = {"cleaned_data_dir": data_dir.as_posix()}
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)

    logger.add(out_dir / "run.log", level="INFO")
    logger.info(f"Encoding {data_dir} -> {out_dir}")

    model = SentenceTransformer(enc.model_name, device=enc.device)
    model.max_seq_length = enc.max_seq_length
    logger.info(f"Encoder {enc.model_name} on {model.device}, max_seq_length {model.max_seq_length}")

    # row i of ids.parquet belongs to embeddings[i]
    for name, id_columns in [("metadata", ["parent_asin"]), ("reviews", ["review_id", "parent_asin"])]:
        ds = Dataset.from_parquet(str(data_dir / f"{name}.parquet"))
        texts = list(ds["text"]) 
        n_tokens = [len(ids) for ids in model.tokenizer(texts, verbose=False)["input_ids"]]
        logger.info(f"{name}: encoding {len(texts)} texts, "
                    f"{sum(n > enc.max_seq_length for n in n_tokens)} over {enc.max_seq_length} tokens get truncated")

        embeddings = model.encode(
            texts, 
            batch_size=enc.batch_size, 
            normalize_embeddings=enc.normalize,
            convert_to_numpy=True, 
            show_progress_bar=True,
        ).astype(np.float32)

        (out_dir / name).mkdir()
        np.save(out_dir / name / "embeddings.npy", embeddings)
        ds.select_columns(id_columns).to_parquet(str(out_dir / name / "ids.parquet"))
        logger.info(f"{name}: saved {embeddings.shape} embeddings + IDs -> {out_dir / name}")

    logger.success(f"Done -> {out_dir}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode cleaned Amazon metadata and reviews.")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to encoder config YAML.")
    parser.add_argument("-d", "--data-dir", type=str, required=True,
                        help="prepare_data run folder to encode, e.g. results/data/2026-12-23_14-10-00.")
    return parser.parse_args()

if __name__ == "__main__":
    main(parse_args())
