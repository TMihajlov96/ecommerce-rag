from dataclasses import dataclass, field
from typing import Optional

import yaml

@dataclass
class DatasetConfig:
    """Dataset configuration class"""

    url: str
    subset: str
    id_key: str
    metadata_endpoint: str
    reviews_endpoint: str
    cache_dir: str

@dataclass
class SamplingConfig:
    """Configuraton for sampling from a dataset"""
    n_samples: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self):
        if self.n_samples:
            self.n_samples = int(self.n_samples)
        if self.seed:
            self.seed = int(self.seed)

@dataclass
class LanguageFilterConfig:
    """Keep only English text (fastText language ID on the whole text)"""
    min_confidence: float = 0.5  # remove a text only if it's non-English with at least this score


@dataclass
class TextFilterConfig:
    """Remove products whose text (title + description + features) is too short to be informative"""
    tokenizer: str = "BAAI/bge-m3"  # use the encoder's tokenizer so counts match what it sees
    min_tokens: int = 10            # products with fewer tokens are removed
    max_tokens: int = 1024          # the encoder's max_seq_length: longer texts are only counted (truncated later)


@dataclass
class AmazonReviewsConfig:
    """Main data class"""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    sampler: SamplingConfig = field(default_factory=SamplingConfig)
    language_filter: LanguageFilterConfig = field(default_factory=LanguageFilterConfig)
    text_filter: TextFilterConfig = field(default_factory=TextFilterConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "AmazonReviewsConfig":
        """Load configuration from YAML file."""

        with open(path, "r", encoding="utf-8") as file:
            confg_dict = yaml.safe_load(file)

        return cls(
            dataset=DatasetConfig(**confg_dict["dataset"]),
            sampler=SamplingConfig(**confg_dict["sampler"]),
            language_filter=LanguageFilterConfig(**(confg_dict.get("language_filter") or {})),
            text_filter=TextFilterConfig(**(confg_dict.get("text_filter") or {})),
        )

#TODO: Maybe add the to_yaml method as well. Estimate if needed first.
