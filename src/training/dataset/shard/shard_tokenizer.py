import logging
from typing import List, Sequence

import numpy as np

from dataset.shard import shard as shard_module
from tokenization import tokenizer as tokenizer_module


logger = logging.getLogger(__name__)


def tokenize_shard(
        shard: shard_module.Shard,
        shard_text_column: str,
        tokenized_shard_path: str,
        tokenizer_path: str,
        special_token_chars: Sequence[str],
        end_of_sequence_char: str) -> int:
    tokenizer = tokenizer_module.Tokenizer.load(tokenizer_path)
    shard_texts = shard.form_column_data(shard_text_column)
    end_of_sequence_token = tokenizer.encode(end_of_sequence_token)
    if end_of_sequence_char not in special_token_chars:
        special_token_chars = special_token_chars + [end_of_sequence_char,]
    tokens: List[int] = []
    for shard_text in shard_texts:
        if shard_text:
            tokens += tokenizer.encode(str(shard_text), special_token_chars)
            tokens += [end_of_sequence_token,]
    token_arr = np.array(tokens, dtype=np.uint32)
    logger.info(
        'Saving %d tokens from %d documents to %s',
        len(token_arr),
        len(shard_texts),
        shard.tokenized_path)
    np.save(tokenized_shard_path, token_arr)
    shard.tokenized_path = tokenized_shard_path
    return len(token_arr)
