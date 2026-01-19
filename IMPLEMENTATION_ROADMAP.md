# Microtron Implementation Roadmap

## プロジェクト概要
Microtronは、nanotronを参考にした3D並列処理対応のLLM学習フレームワークです。
完全にPythonベースで、24GB VRAM（RTX 3090/4090）で1Bモデルの学習を目標とします。

## 実装戦略
- **段階的実装**: 最小限の機能から始めて、徐々に拡張
- **毎日1-2関数**: 持続可能なペースで着実に進める
- **テスト駆動**: 各機能に簡単なテストを追加
- **動作確認優先**: 最適化は後回し、まず動かす

---

## Phase 0: プロジェクトセットアップ（Day 1-3）

### Day 1: プロジェクト基盤 ✓
**目標**: 基本的なディレクトリ構造とユーティリティ

**実装内容**:
1. `src/microtron/__init__.py`: パッケージ初期化
2. `src/microtron/utils.py`: 
   - `set_random_seed(seed: int)`: 乱数シード設定
   - `get_rank()`: 現在のランク取得
   - `get_world_size()`: 総プロセス数取得

**成果物**:
```python
# utils.py の関数シグネチャ
def set_random_seed(seed: int) -> None
def get_rank() -> int
def get_world_size() -> int
```

**テスト方法**:
```python
python -c "from microtron.utils import set_random_seed; set_random_seed(42); print('OK')"
```

---

### Day 2: 設定システム
**目標**: YAMLベースの設定管理

**実装内容**:
1. `src/microtron/config/__init__.py`
2. `src/microtron/config/config.py`:
   - `@dataclass TrainingConfig`: 学習設定
   - `load_config(path: str)`: YAML読み込み
   - `save_config(config, path: str)`: YAML保存

**成果物**:
```python
@dataclass
class TrainingConfig:
    model_name: str
    batch_size: int
    learning_rate: float
    num_epochs: int
    seed: int
```

**テスト方法**:
```python
config = TrainingConfig(...)
save_config(config, "test.yaml")
loaded = load_config("test.yaml")
```

---

### Day 3: ロギングシステム
**目標**: 基本的なロギング機能

**実装内容**:
1. `src/microtron/logging/__init__.py`
2. `src/microtron/logging/logger.py`:
   - `setup_logger(name: str)`: ロガー初期化
   - `log_rank(message, rank=0)`: 特定ランクでログ

**成果物**:
```python
logger = setup_logger("microtron")
log_rank("Starting training", rank=0)
```

---

## Phase 1: 最小限のTransformer（Day 4-10）

### Day 4: Attention基礎
**目標**: シンプルなAttention実装（並列処理なし）

**実装内容**:
1. `src/microtron/nn/__init__.py`
2. `src/microtron/nn/attention.py`:
   - `scaled_dot_product_attention()`: 基本的なアテンション
   - `SelfAttention`: Self-Attentionモジュール

**成果物**:
```python
class SelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        # Q, K, V projections
        # Output projection
    
    def forward(self, x):
        # Multi-head attention
        # Concatenate and project
```

**テスト**:
```python
attn = SelfAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)  # (batch, seq_len, d_model)
out = attn(x)
assert out.shape == x.shape
```

---

### Day 5: MLP実装
**目標**: Feed-Forward Network

**実装内容**:
1. `src/microtron/nn/mlp.py`:
   - `MLP`: 基本的なFeed-Forward
   - `GLU`: Gated Linear Unit

**成果物**:
```python
class MLP(nn.Module):
    def __init__(self, d_model, d_ff, activation="gelu"):
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.activation = get_activation(activation)
    
    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))
```

---

### Day 6: LayerNormとRoPE
**目標**: 正規化と位置エンコーディング

**実装内容**:
1. `src/microtron/nn/normalization.py`:
   - `RMSNorm`: Root Mean Square Normalization
2. `src/microtron/nn/rotary.py`:
   - `RotaryEmbedding`: RoPE実装
   - `apply_rotary_pos_emb()`: RoPE適用関数

**成果物**:
```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    
    def forward(self, x):
        # RMS normalization
```

---

### Day 7-8: Transformerブロック
**目標**: 単一Transformerレイヤー

**実装内容**:
1. `src/microtron/models/transformer_block.py`:
   - `TransformerBlock`: Attention + MLP + Residual

**成果物**:
```python
class TransformerBlock(nn.Module):
    def __init__(self, config):
        self.attention = SelfAttention(...)
        self.mlp = MLP(...)
        self.ln1 = RMSNorm(...)
        self.ln2 = RMSNorm(...)
    
    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
```

---

### Day 9-10: 基本モデル
**目標**: 完全なミニLlamaモデル

**実装内容**:
1. `src/microtron/models/base.py`: ベースモデルクラス
2. `src/microtron/models/llama.py`: 小規模Llamaモデル

**成果物**:
```python
class LlamaModel(nn.Module):
    def __init__(self, config):
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits
```

**マイルストーン**: モデルがforwardパスを実行可能 ✅

---

## Phase 2: シングルGPU学習（Day 11-17）

### Day 11-12: データローダー
**目標**: 基本的なデータローダー

**実装内容**:
1. `src/microtron/data/__init__.py`
2. `src/microtron/data/dataset.py`:
   - `TextDataset`: テキストデータセット
   - トークナイゼーション処理
3. `src/microtron/data/dataloader.py`:
   - `build_dataloader()`: DataLoader構築

**成果物**:
```python
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_length):
        self.tokens = tokenizer(texts)
        self.seq_length = seq_length
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.tokens[idx:idx+seq_length],
            'labels': self.tokens[idx+1:idx+seq_length+1]
        }
```

---

### Day 13-14: オプティマイザー
**目標**: AdamW統合

**実装内容**:
1. `src/microtron/optim/__init__.py`
2. `src/microtron/optim/optimizer.py`:
   - `build_optimizer()`: オプティマイザー作成
   - `get_scheduler()`: 学習率スケジューラー

**成果物**:
```python
def build_optimizer(model, lr, weight_decay):
    return torch.optim.AdamW(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay
    )

def get_scheduler(optimizer, num_training_steps):
    return get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=100,
        num_training_steps=num_training_steps
    )
```

---

### Day 15-16: トレーニングループ
**目標**: 基本的なトレーニングループ

**実装内容**:
1. `src/microtron/trainer/__init__.py`
2. `src/microtron/trainer/simple_trainer.py`:
   - `Trainer`: トレーナークラス
   - `train_step()`: 1ステップの学習
   - `train()`: メインループ

**成果物**:
```python
class Trainer:
    def __init__(self, model, optimizer, dataloader, config):
        self.model = model
        self.optimizer = optimizer
        self.dataloader = dataloader
        self.config = config
    
    def train_step(self, batch):
        self.optimizer.zero_grad()
        outputs = self.model(**batch)
        loss = outputs.loss
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def train(self):
        for epoch in range(self.config.num_epochs):
            for batch in self.dataloader:
                loss = self.train_step(batch)
                print(f"Loss: {loss}")
```

---

### Day 17: チェックポイント
**目標**: モデル保存/読み込み

**実装内容**:
1. `src/microtron/serialize/__init__.py`
2. `src/microtron/serialize/checkpoint.py`:
   - `save_checkpoint()`: チェックポイント保存
   - `load_checkpoint()`: チェックポイント読み込み

**成果物**:
```python
def save_checkpoint(model, optimizer, step, path):
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step
    }
    torch.save(checkpoint, path)

def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint['step']
```

**マイルストーン**: 単一GPUで小規模モデルが学習可能 ✅

---

## Phase 3: データ並列（Day 18-24）

### Day 18-19: DDP基礎
**実装内容**:
1. `src/microtron/parallel/__init__.py`
2. `src/microtron/parallel/distributed.py`:
   - `init_distributed()`: 分散環境初期化
   - `get_world_size()`, `get_rank()`

---

### Day 20-21: DDP統合
**実装内容**:
1. `src/microtron/parallel/data_parallel/ddp.py`:
   - モデルをDDPでラップ
   - 勾配同期処理

---

### Day 22-23: データシャーディング
**実装内容**:
1. `src/microtron/data/distributed_sampler.py`:
   - `DistributedSampler`: データ分割

---

### Day 24: DDP学習
**実装内容**:
1. `src/microtron/trainer/distributed_trainer.py`:
   - DDP対応トレーニングループ

**マイルストーン**: 複数GPU（DP）で学習可能 ✅

---

## Phase 4: メモリ最適化（Day 25-31）

### Day 25-26: Mixed Precision
**実装内容**:
- `torch.cuda.amp` 統合
- FP16/BF16学習

### Day 27-28: Gradient Checkpointing
**実装内容**:
- アクティベーション再計算
- メモリ使用量削減

### Day 29-30: Gradient Accumulation
**実装内容**:
- 勾配蓄積ロジック
- 実効バッチサイズの増大

### Day 31: 統合テスト
**テスト**: 1Bモデルを24GB GPUで学習

**マイルストーン**: 24GB GPUで1Bモデル学習可能 ✅

---

## Phase 5: テンソル並列（Day 32-45）
詳細は後日追加

## Phase 6: パイプライン並列（Day 46-60）
詳細は後日追加

## Phase 7: 高度な機能（Day 61+）
詳細は後日追加

---

## 進捗管理

### Week 1 (Day 1-7)
- [x] プロジェクトセットアップ
- [ ] Attention基礎
- [ ] MLP実装
- [ ] LayerNorm & RoPE

### Week 2 (Day 8-14)
- [ ] Transformerブロック
- [ ] 基本モデル
- [ ] データローダー
- [ ] オプティマイザー

### Week 3 (Day 15-21)
- [ ] トレーニングループ
- [ ] チェックポイント
- [ ] DDP基礎
- [ ] DDP統合

### Week 4 (Day 22-28)
- [ ] データシャーディング
- [ ] DDP学習
- [ ] Mixed Precision
- [ ] Gradient Checkpointing

---

## 参考リソース

### Nanotron構造
- `nanotron/trainer.py`: メイントレーナー実装
- `nanotron/models/llama.py`: Llamaモデル実装
- `nanotron/parallel/`: 並列処理実装
- `nanotron/nn/`: NNコンポーネント

### 学習資料
- PyTorch Documentation
- Megatron-LM論文
- GPipe論文
- ZeRO論文

---

## 次のステップ
1. ✅ IMPLEMENTATION_ROADMAP.md 作成
2. ⏳ プロジェクト構造セットアップ
3. ⏳ Day 1実装開始
