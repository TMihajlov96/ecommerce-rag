import os
from pathlib import Path
import random
from dotenv import load_dotenv

from datasets import Dataset, load_dataset

from configs import AmazonReviewsConfig

import os
import sys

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
    amazon_reviews_config = AmazonReviewsConfig.from_yaml(config_path)

    cache_dir = amazon_reviews_config.dataset.cache_dir

    url = amazon_reviews_config.dataset.url
    subset = amazon_reviews_config.dataset.subset
    id_key = amazon_reviews_config.dataset.id_key

    metadata_endpoint = amazon_reviews_config.dataset.metadata_endpoint
    reviews_endpoint = amazon_reviews_config.dataset.reviews_endpoint

    print("Loaded dataset configs.")

    n_samples = amazon_reviews_config.sampler.n_samples
    seed = amazon_reviews_config.sampler.seed

    print("Loaded sampling configs.")


    output_dir = amazon_reviews_config.results.output_dir

    meta_file = f"{url}/{metadata_endpoint}/meta_{subset}.jsonl"
    reviews_file = f"{url}/{reviews_endpoint}/{subset}.jsonl"

    print("Loading metadata.")

    meta_records = list(_stream_jsonl(meta_file, cache_dir, HF_TOKEN))


    if n_samples is None:
            print("No sampling found. Fetching the entire dataset.")
            reviews = Dataset.from_list(list(_stream_jsonl(reviews_file, cache_dir, HF_TOKEN)))
            print("Fetched dataset from HF.")
                
            return Dataset.from_list(meta_records), reviews

    print(f"Started sampling {n_samples} examples from ds.")
    
    rng = random.Random(seed)
    if n_samples < len(meta_records):
        print("Started sampling.")
        meta_records = rng.sample(meta_records, n_samples)
    sampled_ids = {r[id_key] for r in meta_records}

    review_stream = _stream_jsonl(reviews_file, cache_dir, HF_TOKEN)
    reviews = Dataset.from_list(
        [r for r in review_stream if r[id_key] in sampled_ids]
    )

    print("Dataset:")
    print(f"reviews: {reviews[0]}")
    print(f"metadata: {meta_records[0]}")


    
    return Dataset.from_list(meta_records), reviews


     

if __name__ == "__main__": 
    
    config_path = Path("data/amazon_reviews_config.yaml")

    metadata, reviews = prepare_data(config_path)

     







