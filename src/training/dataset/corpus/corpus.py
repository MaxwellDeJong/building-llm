import dataclasses
import logging
from typing import List

from training.dataset.shard import shard as shard_module


logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Corpus:
    shards: List[shard_module.Shard]

    @property
    def ordered_shards(self) -> List[shard_module.Shard]:
        return sorted(self.shards, key=lambda s: s.raw_path)
