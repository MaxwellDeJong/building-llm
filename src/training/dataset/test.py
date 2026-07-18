import dacite
import yaml

from training.configs import data_config as data_config_module
from training.configs import tokenizer_config as tokenizer_config_module
from training.dataset import tokenizer_trainer as tokenizer_trainer_module
from training.dataset.corpus import corpus_downloader as corpus_downloader_module


data_config_path = '/home/max/Documents/building-llm/src/training/dataset/test_data_config.yaml'
with open(data_config_path, 'r') as f:
    data_dict = yaml.safe_load(f)
data_config = dacite.from_dict(data_class=data_config_module.DataConfig, data=data_dict)

tokenizer_config_path = '/home/max/Documents/building-llm/src/training/dataset/test_tokenizer_config.yaml'
with open(tokenizer_config_path, 'r') as f:
    data_dict = yaml.safe_load(f)
tokenizer_config = dacite.from_dict(data_class=tokenizer_config_module.TokenizerConfig, data=data_dict)

print(f'Data config: {data_config}')
print(f'Tokenizer config: {tokenizer_config}')

corpus_downloader = corpus_downloader_module.CorpusDownloader(data_config, 10_000_000)

tokenizer_trainer = tokenizer_trainer_module.TokenizerTrainer(data_config, tokenizer_config)
tokenizer_trainer.train(corpus_downloader.corpus)