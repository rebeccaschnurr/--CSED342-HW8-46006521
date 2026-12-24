"""Configuration for the optional experiments. All variants use the same BPE."""
from dataclasses import dataclass
from model_config import GPTConfig as BaseConfig


@dataclass(frozen=True)
class GPTConfig(BaseConfig):
    # Number of latest validation records to average, including the best.
    window: int = 1
    temperature: float = 1.0
    cache_depth: int = 4

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.cache_depth <= 4 or self.window < 1 or self.temperature <= 0:
            raise ValueError("Invalid depth, window or temperature.")
