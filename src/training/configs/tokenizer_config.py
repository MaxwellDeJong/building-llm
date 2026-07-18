import dataclasses
import os
from typing import Sequence

_TOKENIZER_EXT = '.pkl'


@dataclasses.dataclass
class TokenizerTrainConfig:
    n_train_shards: int
    shard_sample_fraction: float
    shard_max_chars: int
    tokenizer_save_dir: str
    save_path: str = dataclasses.field(init=False, default='')


@dataclasses.dataclass
class TokenizerConfig:
    train_config: TokenizerTrainConfig
    special_token_chars: Sequence[str]
    end_of_sequence_token_char: str
    vocab_size: int

    def __post_init__(self) -> None:
        tokenizer_file = f'tokenizer_{self.vocab_size}{_TOKENIZER_EXT}'
        self.train_config.save_path = os.path.join(
            self.train_config.tokenizer_save_dir, tokenizer_file)
