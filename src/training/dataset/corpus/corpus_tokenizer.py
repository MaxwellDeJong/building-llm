import concurrent
import logging
import os
from typing import Dict, List

from training.configs import data_config as data_config_module
from training.configs import tokenizer_config as tokenizer_config_module
from training.dataset.corpus import corpus as corpus_module
from training.dataset.shard import shard as shard_module
from training.dataset.shard import shard_tokenizer


logger = logging.getLogger(__name__)

_TOKENIZED_FILE_EXT = '.npy'


def _form_tokenized_shard_path(
        data_config: data_config_module.DataConfig,
        shard: shard_module.Shard) -> str:
    parent_dir = data_config.data_source_config.tokenized_data_dir
    filename = os.path.basename(shard.raw_path)
    filename_without_ext = os.path.splitext(filename)[0]
    return os.path.join(
        parent_dir, f'{filename_without_ext}{_TOKENIZED_FILE_EXT}')


def tokenize_corpus(
        corpus: corpus_module.Corpus,
        tokenizer_path: str,
        n_workers: int,
        data_config: data_config_module.DataConfig,
        tokenizer_config: tokenizer_config_module.TokenizerConfig) -> None:
    uncached_shards: List[shard_module.Shard] = []
    for i, shard in enumerate(corpus.ordered_shards):
        if os.path.exists(shard.tokenized_path):
            logger.info('Shard %d already tokenized. Skipping...', i)
        else:
            logger.info('Shard %d not yet tokenized. Queuing...', i)
            uncached_shards.append(shard)
    workers = min(n_workers, len(uncached_shards))
    futures: Dict[concurrent.futures.Future, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for uncached_idx, shard in enumerate(uncached_shards):
            tokenized_shard_path = _form_tokenized_shard_path(
                data_config, shard)
            fut = pool.submit(
                shard_tokenizer.tokenize_shard,
                shard,
                data_config.data_source_config.text_column,
                tokenized_shard_path,
                tokenizer_path,
                tokenizer_config.special_token_chars,
                tokenizer_config.end_of_sequence_token_char)
            futures[fut] = uncached_idx
        n_additional_cached_shards = 0
        for fut in concurrent.futures.as_completed(futures):
            n_additional_cached_shards += 1
            n_cached_tokens = fut.result()
            logger.info(
                '[%d/%d] Cached %d tokens from shard %d.',
                n_additional_cached_shards,
                len(uncached_shards),
                n_cached_tokens,
                uncached_idx)
