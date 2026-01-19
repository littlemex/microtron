"""
torch.allclose の挙動調査スクリプト

このスクリプトは、torch.allcloseの様々なケースでの挙動を調査し、
はまりどころや注意点を明らかにします。
"""

import torch
import numpy as np


def print_section(title):
    """セクションタイトルを表示"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def test_basic_behavior():
    """基本的な挙動のテスト"""
    print_section("1. 基本的な挙動")
    
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 3.0])
    
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"結果: ✅ 完全に一致する値は True")


def test_default_tolerance():
    """デフォルト許容誤差のテスト"""
    print_section("2. デフォルト許容誤差 (rtol=1e-5, atol=1e-8)")
    
    # 判定式: |a - b| ≤ atol + rtol × |b|
    
    # ケース1: 小さい差
    a = torch.tensor([1.0])
    b = torch.tensor([1.00001])
    diff = abs(a - b).item()
    threshold = 1e-8 + 1e-5 * abs(b).item()
    
    print(f"\nケース1: 小さい相対誤差")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"差分 = {diff:.10f}")
    print(f"閾値 = {threshold:.10f} (atol + rtol × |b|)")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"結果: {'✅ True' if torch.allclose(a, b) else '❌ False'} (差分 < 閾値)")
    
    # ケース2: 大きい差
    a = torch.tensor([1.0])
    b = torch.tensor([1.0001])
    diff = abs(a - b).item()
    threshold = 1e-8 + 1e-5 * abs(b).item()
    
    print(f"\nケース2: 大きい相対誤差")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"差分 = {diff:.10f}")
    print(f"閾値 = {threshold:.10f}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"結果: {'✅ True' if torch.allclose(a, b) else '❌ False'}")


def test_zero_values():
    """ゼロ付近での挙動（重要なはまりどころ）"""
    print_section("3. ⚠️  はまりどころ: ゼロ付近の比較")
    
    # ケース1: ゼロ vs 非常に小さい値
    a = torch.tensor([0.0])
    b = torch.tensor([1e-9])
    
    print(f"\nケース1: ゼロ vs 極小値")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"説明: atol=1e-8 なので、1e-9の差は許容される ✅")
    
    # ケース2: ゼロ vs やや大きい値
    a = torch.tensor([0.0])
    b = torch.tensor([1e-7])
    
    print(f"\nケース2: ゼロ vs 1e-7")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"説明: atol=1e-8 なので、1e-7の差は許容されない ❌")
    
    # ケース3: カスタム許容誤差
    print(f"\nケース3: atol を調整")
    print(f"torch.allclose(a, b, atol=1e-6) = {torch.allclose(a, b, atol=1e-6)}")
    print(f"説明: atol=1e-6 に緩めると許容される ✅")


def test_large_values():
    """大きい値での相対誤差の影響"""
    print_section("4. 大きい値での相対誤差")
    
    # ケース1: 大きい値の小さい相対誤差
    a = torch.tensor([1000000.0])
    b = torch.tensor([1000001.0])
    diff = abs(a - b).item()
    relative_error = diff / a.item()
    
    print(f"\nケース1: 大きい値（100万）")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"絶対誤差 = {diff}")
    print(f"相対誤差 = {relative_error:.10f} (= {relative_error:.2e})")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"説明: rtol=1e-5 なので、1e-6の相対誤差は許容 ✅")
    
    # ケース2: 大きい値の大きい絶対誤差
    a = torch.tensor([1000000.0])
    b = torch.tensor([1000100.0])
    diff = abs(a - b).item()
    relative_error = diff / a.item()
    
    print(f"\nケース2: 100の絶対誤差")
    print(f"a = {a.item()}")
    print(f"b = {b.item()}")
    print(f"絶対誤差 = {diff}")
    print(f"相対誤差 = {relative_error:.10f} (= {relative_error:.2e})")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"説明: 相対誤差が1e-4なのでrtol=1e-5を超える ❌")


def test_dtype_precision():
    """データ型による精度の違い"""
    print_section("5. ⚠️  はまりどころ: データ型による精度")
    
    # FP32
    a_fp32 = torch.tensor([1.0], dtype=torch.float32)
    b_fp32 = torch.tensor([1.0 + 1e-7], dtype=torch.float32)
    
    print(f"\nFP32 (float32):")
    print(f"a = {a_fp32.item():.10f}")
    print(f"b = {b_fp32.item():.10f}")
    print(f"差分 = {abs(a_fp32 - b_fp32).item():.10e}")
    print(f"torch.allclose(a, b) = {torch.allclose(a_fp32, b_fp32)}")
    
    # FP16
    a_fp16 = torch.tensor([1.0], dtype=torch.float16)
    b_fp16 = torch.tensor([1.0 + 1e-3], dtype=torch.float16)  # FP16は精度が低い
    
    print(f"\nFP16 (half):")
    print(f"a = {a_fp16.item():.10f}")
    print(f"b = {b_fp16.item():.10f}")
    print(f"差分 = {abs(a_fp16 - b_fp16).item():.10e}")
    print(f"torch.allclose(a, b) = {torch.allclose(a_fp16, b_fp16)}")
    print(f"⚠️  警告: FP16は精度が低いので、デフォルトのatolでは厳しすぎる可能性")
    
    # BF16
    if torch.cuda.is_available():
        a_bf16 = torch.tensor([1.0], dtype=torch.bfloat16)
        b_bf16 = torch.tensor([1.0 + 1e-3], dtype=torch.bfloat16)
        
        print(f"\nBF16 (bfloat16):")
        print(f"a = {a_bf16.item():.10f}")
        print(f"b = {b_bf16.item():.10f}")
        print(f"差分 = {abs(a_bf16 - b_bf16).item():.10e}")
        print(f"torch.allclose(a, b) = {torch.allclose(a_bf16, b_bf16)}")


def test_nan_inf():
    """NaNとInfの扱い"""
    print_section("6. ⚠️  はまりどころ: NaN と Inf")
    
    # NaN同士の比較
    a = torch.tensor([float('nan')])
    b = torch.tensor([float('nan')])
    
    print(f"\nケース1: NaN 同士")
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"torch.allclose(a, b, equal_nan=False) = {torch.allclose(a, b, equal_nan=False)}")
    print(f"torch.allclose(a, b, equal_nan=True) = {torch.allclose(a, b, equal_nan=True)}")
    print(f"⚠️  重要: equal_nan=True にしないとNaN同士は一致しない！")
    
    # Inf同士の比較
    a = torch.tensor([float('inf')])
    b = torch.tensor([float('inf')])
    
    print(f"\nケース2: Inf 同士")
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"結果: Inf同士は一致する ✅")
    
    # NaN vs 数値
    a = torch.tensor([1.0])
    b = torch.tensor([float('nan')])
    
    print(f"\nケース3: 数値 vs NaN")
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"結果: NaNは何とも一致しない ❌")


def test_device_differences():
    """CPU vs GPU での挙動の違い"""
    print_section("7. CPU vs GPU での違い")
    
    if not torch.cuda.is_available():
        print("⚠️  CUDAが利用不可のため、このテストはスキップされます")
        return
    
    a_cpu = torch.tensor([1.0 + 1e-7])
    b_cpu = torch.tensor([1.0])
    
    a_gpu = a_cpu.cuda()
    b_gpu = b_cpu.cuda()
    
    print(f"\nCPU:")
    print(f"torch.allclose(a, b) = {torch.allclose(a_cpu, b_cpu)}")
    
    print(f"\nGPU:")
    print(f"torch.allclose(a, b) = {torch.allclose(a_gpu, b_gpu)}")
    
    print(f"\n結果: CPU と GPU で {'同じ' if torch.allclose(a_cpu, b_cpu) == torch.allclose(a_gpu, b_gpu) else '異なる'}")


def test_practical_recommendations():
    """実践的な推奨事項のテスト"""
    print_section("8. 実践的な推奨事項")
    
    print("\n【推奨1】FP16/BF16の場合はatolを緩める")
    a_fp16 = torch.tensor([1.0], dtype=torch.float16)
    b_fp16 = torch.tensor([1.001], dtype=torch.float16)
    
    print(f"FP16での比較:")
    print(f"  デフォルト: torch.allclose(a, b) = {torch.allclose(a_fp16, b_fp16)}")
    print(f"  atol=1e-3:  torch.allclose(a, b, atol=1e-3) = {torch.allclose(a_fp16, b_fp16, atol=1e-3)}")
    print(f"  → FP16では atol=1e-3, rtol=1e-3 程度が適切")
    
    print("\n【推奨2】ゼロ付近はatolで制御")
    a = torch.tensor([0.0])
    b = torch.tensor([1e-9])
    
    print(f"ゼロ付近での比較:")
    print(f"  デフォルト: torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"  説明: |0 - 1e-9| = 1e-9 ≤ 1e-8 (atol) なので True")
    
    print("\n【推奨3】大きい値はrtolで制御")
    a = torch.tensor([1e6])
    b = torch.tensor([1e6 + 10])
    relative_error = abs((a - b) / a).item()
    
    print(f"大きい値での比較:")
    print(f"  a = {a.item():.0f}")
    print(f"  b = {b.item():.0f}")
    print(f"  相対誤差 = {relative_error:.2e}")
    print(f"  torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"  説明: 相対誤差 {relative_error:.2e} < rtol(1e-5) なので True")


def test_common_pitfalls():
    """よくあるはまりどころ"""
    print_section("9. ⚠️  よくあるはまりどころ")
    
    print("\n【落とし穴1】型の不一致")
    a = torch.tensor([1.0], dtype=torch.float32)
    b = torch.tensor([1.0], dtype=torch.float64)
    try:
        result = torch.allclose(a, b)
        print(f"FP32 vs FP64: {result}")
        print(f"⚠️  型が違ってもエラーにならない（自動キャスト）")
    except Exception as e:
        print(f"エラー: {e}")
    
    print("\n【落とし穴2】shapeの不一致")
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([1.0])
    try:
        result = torch.allclose(a, b)
        print(f"結果: {result}")
    except Exception as e:
        print(f"❌ エラー: {type(e).__name__}")
        print(f"説明: shapeが異なるとbroadcastingが試みられる")
    
    print("\n【落とし穴3】デバイスの不一致")
    if torch.cuda.is_available():
        a = torch.tensor([1.0])  # CPU
        b = torch.tensor([1.0]).cuda()  # GPU
        try:
            result = torch.allclose(a, b)
            print(f"CPU vs GPU: {result}")
        except Exception as e:
            print(f"❌ エラー: {type(e).__name__}")
            print(f"説明: デバイスが異なるとエラーになる")
    
    print("\n【落とし穴4】gradientの比較")
    a = torch.tensor([1.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)
    
    print(f"requires_grad=True の tensor:")
    print(f"torch.allclose(a, b) = {torch.allclose(a, b)}")
    print(f"✅ requires_gradは無視される（値だけを比較）")


def test_recommended_tolerances():
    """推奨される許容誤差"""
    print_section("10. 推奨される許容誤差設定")
    
    print("\n| データ型 | rtol | atol | 用途 |")
    print("|---------|------|------|------|")
    print("| FP64 (double) | 1e-7 | 1e-10 | 数値計算、研究 |")
    print("| FP32 (float) | 1e-5 | 1e-8 | 一般的な学習（デフォルト）|")
    print("| FP16 (half) | 1e-3 | 1e-5 | Mixed Precision学習 |")
    print("| BF16 (bfloat16) | 1e-2 | 1e-4 | Mixed Precision学習 |")
    
    print("\n実例:")
    
    # FP32の推奨設定
    a = torch.tensor([1.0], dtype=torch.float32)
    b = torch.tensor([1.00001], dtype=torch.float32)
    print(f"\nFP32: torch.allclose(a, b, rtol=1e-5, atol=1e-8)")
    print(f"  結果: {torch.allclose(a, b, rtol=1e-5, atol=1e-8)} ✅")
    
    # FP16の推奨設定
    a = torch.tensor([1.0], dtype=torch.float16)
    b = torch.tensor([1.001], dtype=torch.float16)
    print(f"\nFP16: torch.allclose(a, b, rtol=1e-3, atol=1e-5)")
    print(f"  結果: {torch.allclose(a, b, rtol=1e-3, atol=1e-5)} ✅")


def test_comparison_with_numpy():
    """NumPyのallcloseとの比較"""
    print_section("11. NumPy の allclose との比較")
    
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([1.00001, 2.00001])
    
    a_np = a.numpy()
    b_np = b.numpy()
    
    torch_result = torch.allclose(a, b)
    numpy_result = np.allclose(a_np, b_np)
    
    print(f"PyTorch: torch.allclose(a, b) = {torch_result}")
    print(f"NumPy:   np.allclose(a, b) = {numpy_result}")
    print(f"\n結果: {'✅ 一致' if torch_result == numpy_result else '❌ 不一致'}")
    print(f"説明: デフォルト値は同じなので、通常は一致する")


def main():
    """メイン実行"""
    print("\n" + "🔬" * 40)
    print(" torch.allclose 徹底調査")
    print("🔬" * 40)
    
    test_basic_behavior()
    test_default_tolerance()
    test_zero_values()
    test_large_values()
    test_dtype_precision()
    test_nan_inf()
    test_device_differences()
    test_practical_recommendations()
    test_comparison_with_numpy()
    
    print("\n" + "=" * 80)
    print(" 調査完了！ 詳細は TORCH_ALLCLOSE_PITFALLS.md を参照")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
