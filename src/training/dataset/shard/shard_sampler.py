import logging
import itertools
from typing import Iterable, List

import pyarrow.parquet as pq

from training.configs import data_config as data_config_module
from training.dataset.shard import shard as shard_module


logger = logging.getLogger(__name__)



class ShardSampler:
    def __init__(self, data_config: data_config_module.DataConfig) -> None:
        self._data_config = data_config

    def _sample_documents_from_shard(
            self,
            shard: shard_module.Shard,
            sample_fraction: float,
            max_chars: int) -> List[str]:
        column_data = shard.form_column_data(
            self._data_config.data_source_config.text_column)
        n_chars_to_sample = max(1, int(len(column_data) * sample_fraction))
        sampled_chars = 0
        document_parts: List[str] = []
        for text in column_data[:n_chars_to_sample]:
            if not text:
                continue
            remaining_chars = max_chars - sampled_chars
            if remaining_chars <= 0:
                break
            text_str = str(text)
            document_parts.append(text_str)
            sampled_chars += len(text_str)
        logger.info(
            'Sampled %d chars from %d documents for shard %s',
            sampled_chars,
            len(document_parts),
            shard.raw_path)
        return document_parts

    def sample_shards(
            self,
            shards: Iterable[shard_module.Shard],
            sample_fraction: float,
            max_chars: int) -> shard_module.ShardDocuments:
        shard_documents = [
            self._sample_documents_from_shard(shard, sample_fraction, max_chars)
            for shard in shards]
        # I don't like the nested list comprehension idiom.
        combined_documents = itertools.chain.from_iterable(
            docs for docs in shard_documents)
        return shard_module.ShardDocuments(list(combined_documents))
