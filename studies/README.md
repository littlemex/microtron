# 学び

このディレクトリは作者の学びをまとめるためのもので、プロジェクトの実装側には影響しません。

## Day2: xx

## Day1: src/microtron/utils.py

### Learning 0001

`torch.backends.cudnn.deterministic = True`

__意味__: CuDNNに「決定的な（毎回同じ結果を出す）アルゴリズムだけを使え」と命令

CuDNNは同じ演算（例：畳み込み）を実行する際、__複数のアルゴリズム__ を持っている。デフォルトだと最速非決定。

`torch.backends.cudnn.benchmark = False`

__意味__: CuDNNの「自動チューニング機能」を無効化

### Learning 0002

デフォルトは全プロセスを含むデフォルトグループが作成される。`dist.ProcessGroup` を渡せばそのグループで切って使える（3Dのため）

```
import torch.distributed as dist

dist.init_process_group(backend="nccl")
rank = dist.get_rank()  # 0, 1, 2, or 3
```

### Learning 0003

https://docs.pytorch.org/docs/stable/generated/torch.allclose.html

### Learning 0004

テスト階層はフラット構造を現時点では選択し、今後ファイル増加に伴ってリファクタリングする。

| 規模 | 推奨構造 | 理由 |
|------|---------|------|
| 小規模（<20テストファイル） | フラット | シンプルで十分 |
| 中規模（20-50ファイル） | ハイブリッド | テストタイプで分類 |
| 大規模（50+ファイル） | ミラーまたはハイブリッド | 構造の明確化が重要 |