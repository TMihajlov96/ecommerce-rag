import yaml
from dataclasses import dataclass, field

@dataclass
class EncoderConfig:
    model_name: str = "BAAI/bge-m3"
    batch_size: int = 32
    max_seq_length: int = 1024
    normalize: bool = True
    device: str | None = None


@dataclass
class EncodeDataConfig:
    output_dir: str = "./results/embeddings"
    encoder: EncoderConfig = field(default_factory=EncoderConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "EncodeDataConfig":
        with open(path, "r", encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
        return cls(
            output_dir=cfg.get("output", {}).get("output_dir", "./results/embeddings"),
            encoder=EncoderConfig(**(cfg.get("encoder") or {})),
        )