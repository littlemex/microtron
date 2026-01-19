# Microtron 関数リファレンス

このドキュメントは、Microtronプロジェクトで実装された全ての関数を表形式で一覧化したものです。

---

## 実装済み関数一覧

### src/microtron/utils.py

| 関数名 | シグネチャ | 戻り値 | 何をするか | なぜ必要か | 使用例 |
|--------|-----------|--------|-----------|-----------|--------|
| `set_random_seed` | `(seed: int) → None` | なし | Python/NumPy/PyTorch/CUDAの全乱数シードを設定 | 実験の再現性確保。論文執筆やデバッグに必須 | `set_random_seed(42)` |
| `get_rank` | `(group: Optional[ProcessGroup] = None) → int` | 現在のランク番号（0-based） | 分散環境での現在プロセスのランクを取得。非分散時は0を返す | ログ出力の制御、役割分担（rank 0だけが保存など） | `rank = get_rank()` |
| `get_world_size` | `(group: Optional[ProcessGroup] = None) → int` | 総プロセス数 | 分散環境での総プロセス数を取得。非分散時は1を返す | データ分割、バッチサイズ計算、学習率スケーリング | `world_size = get_world_size()` |
| `is_main_process` | `(rank: Optional[int] = None) → bool` | Trueまたはfalse | 現在のプロセスがメインプロセス（rank 0）かチェック | ログ、チェックポイント保存を1つのプロセスだけに制限 | `if is_main_process(): save()` |
| `get_local_rank` | `() → int` | ローカルランク番号 | ノード内での相対的なランク番号を環境変数から取得 | GPU割り当て（torch.cuda.set_device） | `local_rank = get_local_rank()` |
| `setup_device` | `(local_rank: Optional[int] = None) → torch.device` | デバイスオブジェクト | 学習用デバイス（GPU/CPU）をセットアップ | 自動GPU/CPU判定、正しいデバイス割り当て | `device = setup_device()` |