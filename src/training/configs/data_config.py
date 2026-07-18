import dataclasses


@dataclasses.dataclass
class DataSourceConfig:
    dataset_repo: str
    local_data_dir: str
    tokenized_data_dir: str
    text_column: str
    approx_tokens_per_shard: int


@dataclasses.dataclass
class DataConfig:
    data_source_config: DataSourceConfig
    chinchilla_scaling_factor: float
    n_val_tokens: int
    n_test_tokens: int
