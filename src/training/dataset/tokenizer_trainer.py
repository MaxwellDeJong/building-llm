import logging
import os

from tokenization import tokenizer as tokenizer_module
from training.configs import data_config as data_config_module
from training.configs import tokenizer_config as tokenizer_config_module
from training.dataset.corpus import corpus as corpus_module
from training.dataset.shard import shard_sampler as shard_sampler_module


logger = logging.getLogger(__name__)


class TokenizerTrainer:
    def __init__(
            self,
            data_config: data_config_module.DataConfig,
            tokenizer_config: tokenizer_config_module.TokenizerConfig) -> None:
        self._data_config = data_config
        self._tokenizer_config = tokenizer_config
        self._shard_sampler = shard_sampler_module.ShardSampler(data_config)

    @property
    def tokenizer_cached(self) -> bool:
        return os.path.exists(self._tokenizer_config.train_config.save_path)

    def _form_training_text(self, corpus: corpus_module.Corpus) -> str:
        training_shards = corpus.ordered_shards[
            :self._tokenizer_config.train_config.n_train_shards]
        shard_documents = self._shard_sampler.sample_shards(
            training_shards,
            self._tokenizer_config.train_config.shard_sample_fraction,
            self._tokenizer_config.train_config.shard_max_chars)
        return shard_documents.document_string

    def train(
            self,
            corpus: corpus_module.Corpus,
            overwrite: bool = False) -> tokenizer_module.Tokenizer:
        if self.tokenizer_cached:
            if not overwrite:
                logger.info(
                    'Tokenizer already exists at %s. Skipping training...',
                    save_path)
                return
            logger.info(
                'Overwriting existing tokenizer at %s...', save_path)
        training_text = self._form_training_text(corpus)
        tokenizer = tokenizer_module.Tokenizer()
        tokenizer.train(
            training_text,
            vocab_size=self._tokenizer_config.vocab_size,
            special_token_texts=self._tokenizer_config.special_token_chars)
        save_path = self._tokenizer_config.train_config.save_path
        tokenizer.save(save_path)
        logger.info('Tokenizer saved at %s...', save_path)

    def load_or_train_tokenizer(
            self,
            corpus: corpus_module.Corpus) -> tokenizer_module.Tokenizer:
        save_path = self._tokenizer_config.train_config.save_path
        if self.tokenizer_cached:
            logger.info('Loading cached tokenizer from %s...', save_path)
            return tokenizer_module.Tokenizer.load(save_path)
        return self.train(corpus)
