import logging
import math
import os

from huggingface_hub import hf_hub_download

from training.configs import data_config as data_config_module
from training.dataset.corpus import corpus as corpus_module
from training.dataset.shard import shard as shard_module


logger = logging.getLogger(__name__)


class CorpusDownloader:
    def __init__(
            self,
            data_config: data_config_module.DataConfig,
            n_model_params: int) -> None:
        self._data_config = data_config
        self._n_model_params = n_model_params
        self._downloaded = False

    @property
    def local_data_dir(self) -> str:
        return self._data_config.data_source_config.local_data_dir

    @property
    def n_shards_needed(self) -> int:
        tokens_per_shard = (
            self._data_config.data_source_config.approx_tokens_per_shard)
        n_chinchilla_tokens = (
            self._data_config.chinchilla_scaling_factor *
            self._n_model_params)
        return math.ceil(n_chinchilla_tokens / tokens_per_shard)

    def _form_shard_filename(self, shard_idx: int) -> str:
        return f'shard_{shard_idx:05d}.parquet'

    def _download_shard(self, shard_filename: str) -> None:
        hf_hub_download(
            repo_id=self._data_config.data_source_config.dataset_repo,
            filename=shard_filename,
            repo_type='dataset',
            local_dir=self.local_data_dir)

    def download_shards(self) -> None:
        os.makedirs(self.local_data_dir, exist_ok=True)
        for shard_idx in range(self.n_shards_needed):
            shard_filename = self._form_shard_filename(shard_idx)
            shard_path = os.path.join(self.local_data_dir, shard_filename)
            if os.path.exists(shard_path):
                logger.info(
                    'Local file %s already exists at %s. Skipping...',
                    shard_filename,
                    self.local_data_dir)
            else:
                logger.info(
                    'Downloading file %s to directory %s...',
                    shard_filename,
                    self.local_data_dir)
                self._download_shard(shard_filename)
        self._downloaded = True

    @property
    def corpus(self) -> corpus_module.Corpus:
        if not self._downloaded:
            self.download_shards()
        shard_paths = [
            os.path.join(
                self.local_data_dir, self._form_shard_filename(shard_idx))
            for shard_idx in range(self.n_shards_needed)]
        shards = [
            shard_module.Shard(
                raw_path=shard_path, tokenized_path=None, documents=None)
            for shard_path in shard_paths]
        return corpus_module.Corpus(shards)
