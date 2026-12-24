from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt


class Config(BaseModel):
    """Base for every config: unknown keys are errors, so typos in a YAML are caught."""

    model_config = ConfigDict(extra="forbid")


class ResultsConfig(Config):
    """Where runs are saved, one timestamped folder each."""

    output_dir: Path


#### Preparation ####
class DatasetConfig(Config):
    """Hugging Face dataset to load."""

    url: str
    subset: str
    id_key: str
    metadata_endpoint: str
    reviews_endpoint: str
    cache_dir: str


class SamplerConfig(Config):
    """Product sample size (None keeps every product) and seed."""

    n_samples: PositiveInt | None
    seed: int


class LanguageFilterConfig(Config):
    """Confidence from which non-English products are removed."""

    min_confidence: float = Field(ge=0.0, le=1.0)


class TextFilterConfig(Config):
    """Fewest words a product text needs."""

    min_words: NonNegativeInt


class PreparationConfig(Config):
    """Settings for scripts/prepare_data.py."""

    dataset: DatasetConfig
    sampler: SamplerConfig
    language_filter: LanguageFilterConfig
    text_filter: TextFilterConfig
    results: ResultsConfig


#### Encoding ####
class EncoderConfig(Config):
    """Sentence-transformers model and batching settings."""

    model_name: str
    batch_size: PositiveInt
    max_seq_length: PositiveInt
    normalize: bool
    device: str | None


class EncodingConfig(Config):
    """Settings for scripts/encode.py."""

    preparation_dir: Path
    encoder: EncoderConfig
    results: ResultsConfig


#### Indexing ####
class ChromaConfig(Config):
    """Chroma database and collection names."""

    persist_dir: Path
    products_collection: str
    reviews_collection: str
    space: str


class MetadataConfig(Config):
    """Columns stored as metadata. Product details and review images are always added."""

    product_fields: list[str]
    review_fields: list[str]


class IndexingConfig(Config):
    """Settings for scripts/build_index.py."""

    encoding_dir: Path
    chroma: ChromaConfig
    metadata: MetadataConfig


#### Read and save ####
def read_config[T: Config](path: Path, config_type: type[T]) -> T:
    """Read a YAML file and validate its settings.

    Args:
        path: YAML file to read.
        config_type: Config class to validate against, e.g. PreparationConfig.
    """
    with open(path, encoding="utf-8") as file:
        return config_type.model_validate(yaml.safe_load(file))


def save_config(config: Config, path: Path) -> None:
    """Save a config to a YAML file.

    Args:
        config: Config to save.
        path: YAML file to write.
    """
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config.model_dump(mode="json"), file, sort_keys=False)
