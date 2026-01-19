# torch.allclose 完全ガイド：はまりどころと対策

**調査日**: 2026年1月19日  
**調査スクリプト**: `studies/torch_allclose_investigation.py`

## 📋 目次

1. [基本仕様](#基本仕様)
2. [判定式の理解](#判定式の理解)
3. [重要な発見](#重要な発見)
4. [はまりどころ集](#はまりどころ集)
5. [ベストプラクティス](#ベストプラクティス)
6. [Microtronでの推奨設定](#microtronでの推奨設定)

---

## 基本仕様

### 関数シグネチャ

```python
torch.allclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False) → bool
```

### パラメータ

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `input` | - | 比較元のテンソル |
| `other` | - | 比較先のテンソル |
| `rtol` | 1e-05 | 相対許容誤差 (relative tolerance) |
| `atol` | 1e-08 | 絶対許容誤差 (absolute tolerance) |
| `equal_nan` | False | NaN同士を等しいとみなすか |

---

## 判定式の理解

### 基本判定式

```
|input - other| ≤ atol + rtol × |other|
```

### 2つの誤差の役割

| 誤差 | 役割 | いつ効く |
|------|------|---------|
| **atol** (絶対誤差) | 固定の許容範囲 | **ゼロ付近や小さい値**の比較 |
| **rtol** (相対誤差) | 値に比例する許容範囲 | **大きい値**の比較 |

### 実例で理解

#### 例1: ゼロ付近（atol が効く）

```python
a = torch.tensor([0.0])
b = torch.tensor([1e-9])

# 判定: |0 - 1e-9| ≤ 1e-8 + 1e-5 × 0
#       1e-9 ≤ 1e-8  → True ✅
```

**解釈**: ゼロ付近では`|other|`が小さいので、`rtol × |other|`の項が効かない。`atol`だけで判定される。

#### 例2: 大きい値（rtol が効く）

```python
a = torch.tensor([1000000.0])
b = torch.tensor([1000001.0])

# 判定: |1000000 - 1000001| ≤ 1e-8 + 1e-5 × 1000001
#       1 ≤ 1e-8 + 10.00001
#       1 ≤ 10.00001  → True ✅
```

**解釈**: 大きい値では`rtol × |other|`の項が支配的。相対誤差で判定される。

---

## 重要な発見

### 🔴 発見1: デフォルト設定は意外と厳しい + 浮動小数点の罠

**実験結果（実測値）**:
```python
a = torch.tensor([1.0])
b = torch.tensor([1.00001])

# 実測
差分 = 0.0000100136     # 内部表現の微妙なズレ
閾値 = 0.0000100101
torch.allclose(a, b)  # → False ❌
```

**なぜFalseか**:
- 理論値: 差分 = 0.00001 = 1e-5
- 実測値: 差分 = 0.0000100136 （わずかに大きい！）
- 閾値: 1e-8 + 1e-5 × 1 = 0.0000100101
- **0.0000100136 > 0.0000100101** → False

**重要な教訓**:
1. ⚠️ 浮動小数点の**内部表現**による微妙なズレ
2. ⚠️ ギリギリの値では予測不可能な挙動
3. ✅ 安全マージンを持たせるべき（1桁余裕を持つ）

**推奨**:
```python
# ❌ 危険: ギリギリ
torch.allclose(a, b, rtol=1e-5)  # Falseになる可能性

# ✅ 安全: 1桁余裕
torch.allclose(a, b, rtol=1e-4)  # より確実
```

---

### 🟡 発見2: FP16ではデフォルト設定が使えない

**調査結果**:
```python
a = torch.tensor([1.0], dtype=torch.float16)
b = torch.tensor([1.001], dtype=torch.float16)  # 0.1%の誤差

torch.allclose(a, b)  # → False ❌
torch.allclose(a, b, atol=1e-3, rtol=1e-3)  # → True ✅
```

**FP16の精度限界**:
- 仮数部: 10ビット → 約3桁の精度
- デフォルトのrtol=1e-5（5桁）は無理

**教訓**: FP16/BF16を使う場合、許容誤差を**必ず緩める**必要がある。

---

### 🔵 発見3: NaN同士はデフォルトで一致しない

**調査結果**:
```python
a = torch.tensor([float('nan')])
b = torch.tensor([float('nan')])

torch.allclose(a, b, equal_nan=False)  # → False ❌
torch.allclose(a, b, equal_nan=True)   # → True ✅
```

**理由**: IEEE 754規格で `NaN ≠ NaN`

**教訓**: モデルの出力にNaNが含まれる可能性がある場合、`equal_nan=True`が必要。

---

## はまりどころ集

### ⚠️  落とし穴1: ゼロ付近の比較が予想外

```python
# 一見同じに見えるが...
a = torch.tensor([0.0])
b = torch.tensor([1e-7])

torch.allclose(a, b)  # → False ❌ (atol=1e-8 より大きい)
```

**対策**:
```python
# ゼロ付近の比較では atol を明示的に緩める
torch.allclose(a, b, atol=1e-6)  # → True ✅
```

---

### ⚠️  落とし穴2: FP16でテストが壊れる

```python
# FP32では通るテスト
def test_fp32():
    a = compute_output_fp32()
    b = expected_output_fp32()
    assert torch.allclose(a, b)  # ✅ Pass

# FP16に変えるとFailする！
def test_fp16():
    a = compute_output_fp16()  # FP16では精度が落ちる
    b = expected_output_fp16()
    assert torch.allclose(a, b)  # ❌ Fail!
```

**対策**:
```python
# データ型に応じて許容誤差を調整
def assert_close(a, b, dtype):
    if dtype == torch.float16:
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)
    elif dtype == torch.bfloat16:
        assert torch.allclose(a, b, rtol=1e-2, atol=1e-4)
    else:  # float32, float64
        assert torch.allclose(a, b)  # デフォルト
```

---

### ⚠️  落とし穴3: NaNで予期しないFail

```python
# モデルが不安定でNaNを出力
output = model(input)  # → tensor([1.0, nan, 3.0])
expected = torch.tensor([1.0, nan, 3.0])

torch.allclose(output, expected)  # → False ❌ (NaNが一致しない)
```

**対策**:
```python
# NaNを許容する
torch.allclose(output, expected, equal_nan=True)  # → True ✅
```

---

### ⚠️  落とし穴4: デバイス不一致でクラッシュ

```python
a = torch.tensor([1.0])  # CPU
b = torch.tensor([1.0]).cuda()  # GPU

torch.allclose(a, b)  # → RuntimeError! 💥
```

**対策**:
```python
# 事前に同じデバイスに移動
torch.allclose(a.cpu(), b.cpu())  # ✅
# または
torch.allclose(a, b.to(a.device))  # ✅
```

---

## ベストプラクティス

### 推奨1: データ型に応じた許容誤差

| データ型 | rtol | atol | 理由 |
|---------|------|------|------|
| **FP64** (double) | 1e-7 | 1e-10 | 15桁の精度 → 厳密な比較可能 |
| **FP32** (float) | 1e-5 | 1e-8 | 7桁の精度 → デフォルトで適切 |
| **FP16** (half) | 1e-3 | 1e-5 | 3桁の精度 → 大きく緩める |
| **BF16** (bfloat16) | 1e-2 | 1e-4 | 2-3桁の精度 → さらに緩める |

### 推奨2: ヘルパー関数を作る

```python
def assert_tensors_close(a, b, dtype=None, equal_nan=False):
    """
    データ型に応じて適切な許容誤差で比較
    """
    if dtype is None:
        dtype = a.dtype
    
    if dtype == torch.float16:
        rtol, atol = 1e-3, 1e-5
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-4
    elif dtype == torch.float64:
        rtol, atol = 1e-7, 1e-10
    else:  # float32
        rtol, atol = 1e-5, 1e-8
    
    assert torch.allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan), \
        f"Tensors not close: max diff = {(a - b).abs().max().item()}"
```

### 推奨3: デバイスを統一してから比較

```python
def safe_allclose(a, b, **kwargs):
    """デバイスを統一してから比較"""
    # 両方CPUに移動してから比較
    return torch.allclose(a.cpu(), b.cpu(), **kwargs)
```

---

## Microtronでの推奨設定

### テストコードでの使い方

#### ❌ 避けるべき書き方

```python
def test_bad():
    # 問題1: データ型を考慮していない
    a_fp16 = model_fp16(input)
    b_fp16 = expected
    assert torch.allclose(a_fp16, b_fp16)  # Fail しやすい
    
    # 問題2: NaNを考慮していない
    a = model(unstable_input)  # NaNが出る可能性
    assert torch.allclose(a, expected)  # NaNでFail
```

#### ✅ 推奨される書き方

```python
def test_good():
    # データ型に応じた許容誤差
    a_fp16 = model_fp16(input)
    b_fp16 = expected
    assert torch.allclose(a_fp16, b_fp16, rtol=1e-3, atol=1e-5)
    
    # NaNを許容
    a = model(unstable_input)
    assert torch.allclose(a, expected, equal_nan=True)
    
    # または、より詳細なエラーメッセージ
    if not torch.allclose(a, expected, rtol=1e-3, atol=1e-5):
        max_diff = (a - expected).abs().max()
        raise AssertionError(f"Max difference: {max_diff}")
```

---

## 本番コードでの注意点

### 注意1: 学習中の検証には使わない

```python
# ❌ 悪い例: 学習ループ内で使用
for batch in dataloader:
    loss = model(batch)
    if torch.allclose(loss, prev_loss):  # 遅い！
        print("収束しました")
```

**理由**: `allclose`は要素ごとの比較で遅い

**対策**:
```python
# ✅ 良い例: 単純な比較
if abs(loss - prev_loss) < threshold:
    print("収束しました")
```

### 注意2: アサーション用途限定

**適切な用途**:
- ✅ ユニットテスト
- ✅ デバッグ時の検証
- ✅ 数値精度の確認

**不適切な用途**:
- ❌ 学習ループ内の判定
- ❌ 本番の条件分岐
- ❌ パフォーマンス重視の処理

---

## 実践例: Microtronのテスト改善

### 現在のテスト（改善前）

```python
def test_set_random_seed():
    seed = 42
    set_random_seed(seed)
    torch_random_1 = torch.rand(10)
    
    set_random_seed(seed)
    torch_random_2 = torch.rand(10)
    
    assert torch.allclose(torch_random_1, torch_random_2)
    # 問題: PyTorchしかテストしていない
```

### 改善版テスト

```python
def test_set_random_seed():
    """全ライブラリの乱数シードが正しく設定されることを確認"""
    seed = 42
    
    # Python random
    set_random_seed(seed)
    py_random_1 = [random.random() for _ in range(10)]
    set_random_seed(seed)
    py_random_2 = [random.random() for _ in range(10)]
    assert py_random_1 == py_random_2, "Python random not reproducible"
    
    # NumPy random
    set_random_seed(seed)
    np_random_1 = np.random.rand(10)
    set_random_seed(seed)
    np_random_2 = np.random.rand(10)
    assert np.allclose(np_random_1, np_random_2), "NumPy random not reproducible"
    
    # PyTorch random
    set_random_seed(seed)
    torch_random_1 = torch.rand(10)
    set_random_seed(seed)
    torch_random_2 = torch.rand(10)
    assert torch.allclose(torch_random_1, torch_random_2), "PyTorch random not reproducible"
    
    # CUDA random (if available)
    if torch.cuda.is_available():
        set_random_seed(seed)
        cuda_random_1 = torch.rand(10, device='cuda')
        set_random_seed(seed)
        cuda_random_2 = torch.rand(10, device='cuda')
        assert torch.allclose(cuda_random_1, cuda_random_2), "CUDA random not reproducible"
```

---

## 実験結果サマリー表

### 実測値に基づく挙動確認

| テストケース | a | b | 実測差分 | 計算閾値 | 結果 | 備考 |
|------------|---|---|---------|---------|------|------|
| 完全一致 | 1.0 | 1.0 | 0 | - | True ✅ | 当然一致 |
| 微小誤差 | 1.0 | 1.00001 | 1.0136e-5 | 1.0101e-5 | **False** ❌ | 浮動小数点の罠 |
| やや大誤差 | 1.0 | 1.0001 | 1.0002e-4 | 1.0110e-5 | False ❌ | 閾値を大幅超過 |
| ゼロ vs 極小 | 0.0 | 1e-9 | 1e-9 | 1e-8 | True ✅ | atol内 |
| ゼロ vs 小 | 0.0 | 1e-7 | 1e-7 | 1e-8 | False ❌ | atol超過 |
| 大値 vs +1 | 1e6 | 1e6+1 | 1.0 | 10.0 | True ✅ | rtolが効く |
| 大値 vs +100 | 1e6 | 1e6+100 | 100.0 | 10.0 | False ❌ | rtol超過 |

### 境界値の実験結果

**atolの境界**（ゼロ付近）:
- 1e-9: True ✅
- 1e-8: ギリギリTrue（境界）
- 1e-7: False ❌

**rtolの境界**（大きい値）:
- 1e-6の相対誤差: True ✅
- 1e-5の相対誤差: ギリギリTrue（境界）
- 1e-4の相対誤差: False ❌

## データ型別の推奨設定まとめ

### クイックリファレンス表（実験結果を反映）

| データ型 | rtol | atol | 安全マージン | コード例 |
|---------|------|------|-------------|---------|
| FP64 | `1e-7` | `1e-10` | 理論的に厳密でOK | `torch.allclose(a, b, rtol=1e-7, atol=1e-10)` |
| FP32 | `1e-4` | `1e-7` | **1桁余裕** 推奨 | `torch.allclose(a, b, rtol=1e-4, atol=1e-7)` |
| FP16 | `1e-3` | `1e-5` | 実験で確認済み | `torch.allclose(a, b, rtol=1e-3, atol=1e-5)` |
| BF16 | `1e-2` | `1e-4` | さらに緩める | `torch.allclose(a, b, rtol=1e-2, atol=1e-4)` |

**重要**: FP32でもデフォルト（rtol=1e-5）ではギリギリ。**rtol=1e-4**に緩めると安全。

### Microtron用ヘルパー関数（提案）

```python
# src/microtron/testing.py (将来作成)

def assert_tensors_equal(a, b, dtype=None, equal_nan=False, msg=""):
    """
    Microtron用のテンソル比較関数。
    データ型に応じて適切な許容誤差を自動設定。
    """
    if dtype is None:
        dtype = a.dtype
    
    # データ型別の許容誤差
    tolerance_map = {
        torch.float64: (1e-7, 1e-10),
        torch.float32: (1e-5, 1e-8),
        torch.float16: (1e-3, 1e-5),
        torch.bfloat16: (1e-2, 1e-4),
    }
    
    rtol, atol = tolerance_map.get(dtype, (1e-5, 1e-8))
    
    # デバイスを統一（CPU）
    a_cpu = a.cpu() if a.is_cuda else a
    b_cpu = b.cpu() if b.is_cuda else b
    
    # 比較
    if not torch.allclose(a_cpu, b_cpu, rtol=rtol, atol=atol, equal_nan=equal_nan):
        max_diff = (a_cpu - b_cpu).abs().max().item()
        relative_diff = ((a_cpu - b_cpu).abs() / (b_cpu.abs() + 1e-10)).max().item()
        raise AssertionError(
            f"{msg}\n"
            f"Tensors not close:\n"
            f"  Max absolute diff: {max_diff:.2e}\n"
            f"  Max relative diff: {relative_diff:.2e}\n"
            f"  Tolerance: rtol={rtol:.2e}, atol={atol:.2e}\n"
            f"  dtype: {dtype}"
        )
```

---

## チェックリスト: テスト作成時

- [ ] データ型を確認したか？（FP16/BF16なら許容誤差を緩める）
- [ ] ゼロ付近の値を扱うか？（atolを適切に設定）
- [ ] NaNが発生する可能性はあるか？（equal_nan=Trueを検討）
- [ ] デバイスは統一されているか？（CPU vs GPUでエラー）
- [ ] エラーメッセージは十分か？（差分の大きさを表示）

---

## まとめ

### 🎯 重要ポイント

1. ⚠️  **デフォルト設定は厳しい**: rtol=1e-5 は5桁の精度を要求
2. ⚠️  **FP16では必ず緩める**: rtol=1e-3, atol=1e-5 推奨
3. ⚠️  **NaN対策**: `equal_nan=True` を忘れずに
4. ⚠️  **デバイス統一**: CPU/GPU混在はエラー
5. ✅ **用途を限定**: テスト専用、本番コードでは使わない

### 📚 参考リンク

- PyTorch公式: https://pytorch.org/docs/stable/generated/torch.allclose.html
- NumPy公式: https://numpy.org/doc/stable/reference/generated/numpy.allclose.html
- IEEE 754浮動小数点: https://en.wikipedia.org/wiki/IEEE_754

---

**作成日**: 2026年1月19日  
**調査担当**: Microtron Contributors  
**次のアクション**: テストコードの改善（オプション）
