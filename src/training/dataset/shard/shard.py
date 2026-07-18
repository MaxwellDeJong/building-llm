import dataclasses
from typing import List, Optional, Sequence

import pyarrow.parquet as pq


@dataclasses.dataclass
class ShardDocuments:
    documents: Sequence[str]

    @property
    def document_string(self) -> str:
        return '\n'.join(self.documents)


@dataclasses.dataclass
class Shard:
    raw_path: str
    tokenized_path: Optional[str]
    documents: Optional[ShardDocuments]

    def form_column_data(self, text_column: str) -> List[str]:
        table = pq.read_table(self.raw_path, columns=[text_column])
        # TODO(max): Should this contain the str map to make the typing correct?
        return table[text_column].to_pylist()
