# Microtron リファクタリング TODO

**更新日**: 2026年1月19日  

---

## 🔴 優先度: 高（即座に対応）

### テスト改善

- [ ] **test_utils.py: Python randomのテスト追加**
  - 現在PyTorchのみ、Python randomも検証必要
  
- [ ] **test_utils.py: NumPy randomのテスト追加**
  - np.random.randでシード再現性を確認

- [ ] **test_utils.py: CUDA randomのテスト追加**
  - GPU環境でCUDA乱数の再現性を確認

- [ ] **テストヘルパー関数: assert_tensors_equal() 作成**
  - データ型に応じた許容誤差を自動設定
  - `studies/TORCH_ALLCLOSE_PITFALLS.md` 参照

### ドキュメント

- [ ] **utils.py: set_random_seed()のdocstring拡充**
  - 設定対象（Python/NumPy/PyTorch/CUDA）を明記
  - 各ライブラリでの影響を説明

---

## 🟡 優先度: 中（近日中に対応）

### Docker環境テスト（Day 18以降）

#### Step 1: torchrunでの簡易テスト（Dockerなし）
- [ ] **tests/distributed/__init__.py作成**
  - 分散テスト用ディレクトリ
  
- [ ] **tests/distributed/test_init_process_group.py**
  - dist.init_process_group()の基本テスト
  - `torchrun --nproc_per_node=4`で実行
  
- [ ] **tests/distributed/test_simple_allreduce.py**
  - all_reduceの動作確認
  - 通信テストの基礎

#### Step 2: Docker環境構築
- [ ] **Dockerfile作成**
  - CPU版PyTorchイメージ
  - uv対応、基本開発環境
  
- [ ] **Dockerfile.gpu作成**
  - nvidia/cuda:12.1ベース
  - GPU版PyTorch + cuDNN
  
- [ ] **docker-compose-test.yml作成**
  - 4サービス構成（rank 0-3）
  - 環境変数（RANK, WORLD_SIZE, MASTER_ADDR）設定
  - ネットワーク設定

#### Step 3: Docker分散テスト
- [ ] **tests/distributed/test_ddp_docker.py**
  - Docker環境でのDDPテスト
  - プロセス間通信の検証
  
- [ ] **scripts/run_docker_tests.sh**
  - Docker Composeテスト自動化スクリプト
  - ログ収集と結果集約

#### Step 4: ドキュメント化
- [ ] **docs/DOCKER_TESTING.md作成**
  - Docker環境構築手順
  - torchrun vs Dockerの使い分け
  - トラブルシューティング

### コード整理

- [ ] **utils.py: 型ヒントの一貫性確認**
  - 全関数で型ヒントが正しいか確認

- [ ] **setup.py削除を検討**
  - pyproject.tomlで十分なら削除

### ドキュメント拡充

- [ ] **examples/ ディレクトリに簡単な使用例追加**
  - `examples/simple_usage.py`
  - 各関数の実践的な使い方

- [ ] **FUNCTION_REFERENCE.md: 自動生成を検討**
  - docstringから自動生成できないか調査

### テスト拡充

- [ ] **conftest.py作成**
  - pytest fixturesの共通化
  - テストデータの一元管理

- [ ] **カバレッジ測定**
  - `pytest --cov=microtron tests/`
  - 80%以上を目標

---

## 🟢 優先度: 低（将来的に対応）

### パフォーマンス

- [ ] **utils.py: 分散関数のキャッシュ化**
  - get_rank(), get_world_size()の結果をキャッシュ
  - 頻繁に呼ばれるのでパフォーマンス向上

- [ ] **ベンチマークスクリプト作成**
  - 各関数の実行時間測定
  - ボトルネック特定

### 構造変更（Day 30以降）

- [ ] **テストディレクトリの階層化**
  - `tests/unit/`, `tests/integration/` に分割
  - 複雑なテストが増えたら実施

- [ ] **src/microtron/testing.py 追加**
  - テスト用ヘルパー関数を集約
  - `assert_tensors_equal()` など

- [ ] **CI/CD設定**
  - GitHub Actions
  - 自動テスト実行

### ドキュメント

- [ ] **CONTRIBUTING.md作成**
  - コントリビューションガイドライン
  - コーディング規約

- [ ] **API documentation自動生成**
  - Sphinx導入
  - docstringからHTML生成

---

## 🔧 技術的負債メモ

### 既知の制限事項

1. **utils.py: 非分散環境での動作のみ**
   - 実際の分散環境でのテストは Day 18以降

2. **CuDNN設定の硬直性**
   - 決定性モードが固定、設定で切り替え不可
   - Day 2の設定システムで対応予定

3. **エラーハンドリング不足**
   - 異常系のテストがない
   - 将来的に追加

### 将来的な改善アイデア

1. **ロギング強化**
   - 関数呼び出しをトレース
   - デバッグモードの追加

2. **型チェック**
   - mypy導入
   - 静的型チェックの自動化

3. **パフォーマンスプロファイリング**
   - cProfile統合
   - ボトルネック可視化
