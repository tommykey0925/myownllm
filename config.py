"""ハイパーパラメータ設定"""

from dataclasses import dataclass
import torch


@dataclass
class Config:
    # 各ヘッドに均等に分けるため、n_embd は n_head の倍数にする。
    n_embd: int = 256
    n_head: int = 8
    n_layer: int = 6
    block_size: int = 128
    dropout: float = 0.1

    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 20000
    eval_interval: int = 1000
    eval_iters: int = 200

    data_path: str = "data/input.txt"
    checkpoint_path: str = "checkpoint.pt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
