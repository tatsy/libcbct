# Vulkan 版 FDK のオペレータ移行マイルストーン

計画の起点は `dev` の `64cefc2`（2026-12-21 に確認）。チェック欄は各マイルストーンの完了条件を表す。

**M6 の実装と Linux・macOS・Windows の実機テストを完了。M5 の Apple Silicon 実測は使用した ICD が未確認。** [M1 の基準値](benchmarks/vulkan-fdk-baseline.md)、[M2・M3 の検証結果](../tests/README.md#independent-reference-and-vulkan-operators)、[M4・M5 の計測結果](benchmarks/vulkan-fdk-operators.md)と [macOS の実行手順](benchmarks/vulkan-fdk-operators.md#macos)を参照。

**ゴールは、ライブラリと CLI が同じ Vulkan オペレータで FDK 再構成を実行し、その結果を独立した CPU 参照実装で検証できること。** CPU 参照実装はテスト専用とし、製品のバックエンドや実行時のフォールバックには使わない。対象は Ram-Lak と Shepp-Logan を使う FDK に限る。

| 順序 | 成果物 | 完了を示す証拠 |
|---|---|---|
| M1 | 独立した CPU 参照実装と移行前の基準値 | GPU なしで実行できる参照テストと現行版の計測記録 |
| M2 | Vulkan セッションと分割ボリューム | 固定長 Descriptor Array を使った境界テスト |
| M3 | 3 つの Vulkan オペレータ | 各演算の入力・出力を直接検証するテスト |
| M4 | 共通レシピによる Vulkan FDK | 全ボクセルの数値比較と転送・確保の記録 |
| M5 | 性能・対応環境の検証結果 | 移行前後の比較表と対応できるサイズの記録 |
| M6 | Vulkan に統一したライブラリ、CLI、ビルド | クリーンビルド、利用側のテスト、移行手順 |

M1 で比較基準を確立し、M2 から M4 で新しい実行経路を作る。M5 まで現行の再構成クラスと公開 API を維持する。削除を伴う変更は M6 にまとめる。

## 設計の前提

- [FDK レシピ](../src/Reconstruction/detail/FdkRecipe.h) が投影順、角度、重み付け、フィルタ、逆投影の呼び出し順を決める。各演算の入出力は [Operators.h](../src/Reconstruction/Operators.h) に定義する。
- 1 回の再構成で使う Vulkan デバイスと実行コンテキストは各 1 つ。セッションがバッファ、FFT、Slang SPIR-V、コマンド発行、同期、リソース寿命を管理する。既存の Vulkan 実装を活用し、関連するクラスは同じファイルにまとめる。
- 計算開始前に全投影と不変の係数を GPU に配置し、最後に完成したボリュームを読み戻す。投影ループ内のホスト転送は行わない。必要な容量を確保できない場合は、要求量と制約を明示して停止する。
- ボリュームは固定長 Descriptor Array で扱う。単一ブロックでも同じカーネルを使う。64 ビットインデックス拡張、Buffer Device Address、可変長配列、別方式への自動切り替えは必要性が判明するまで保留する。
- 反復再構成、Python バインディング、複数 GPU、バックエンドの混在は今回の範囲外。

[開発方針](../AGENTS.md)に従い、製品は Vulkan のみを使用する。CPU はテスト専用の独立した参照実装として維持する。[移行手順](../README.md#migration-to-vulkan-fdk)を参照。

## M1　CPU 参照実装と比較基準を確立する

移行前の `Feldkamp` は CPU オペレータを組み合わせ、`FeldkampCpu` と `FeldkampVulkan` はそれぞれ独立した投影ループを持っていた。M1 で製品の変更に依存しない比較基準を作成した。

- [x] [FdkReference.h](../tests/FdkReference.h) の直接計算と [Phantom.h](../tests/Phantom.h) の入力生成を活用する。必要な CPU 再構成処理をテスト専用に切り出し、製品のレシピ、Slang カーネル、Vulkan FFT に依存せず実行できることを確認する。
- [x] [既存の数値契約](../tests/test_fdk_contracts.cpp) を参照実装にも適用する。球体ファントム（入力 128×128×180、出力 64³）と矩形検出器（入力 17×19×7、出力 17×19×5）を両フィルタで固定し、現行 CPU・Vulkan 版の結果を記録する。
- [x] 現行 Vulkan 版の Release ビルドで、実行時間、転送バイト数、バッファ確保回数、ピークメモリ使用量を記録する。同じ GPU で利用可能な場合は現行 CUDA 版も比較に含める。[旧 CUDA/PTX 計測](benchmarks/cuda-slang-transition.md) は測定条件が異なるため参考値として扱う。

## M2　Vulkan セッションと分割ボリュームを実装する

[TensorView](../src/Reconstruction/Execution.h) からは X 軸連続の論理形状を見せる。投影画像は `[x,y]`、サイノグラムは `[x,y,view]`、ボリュームは `[x,y,z]` とする。物理バッファの分割はレシピから隠す。

- [x] [VulkanCompute](../src/Utils/VulkanCompute.cpp) と [SlangSpirvKernel](../src/Utils/SlangSpirvKernel.cpp) を拡張し、Slang のリフレクションから各 binding の配列長を読み取る。レイアウト、プール、書き込み、上限検査で binding 数と descriptor 総数を区別する。未使用要素にも有効なダミーバッファを設定する。
- [x] FP32 ボリュームを Z スライス単位で分割する。配列長 16、1 ブロックの目標上限 1 GiB を初期候補とし、M5 の計測で見直す。ホストではサイズ計算のオーバーフローを検出し、シェーダーではブロック内の要素番号を 32 ビットで扱う。
- [x] 実行前に `shaderStorageBufferArrayDynamicIndexing` を確認して有効化する。バッファ範囲、単一確保サイズ、配列長、ステージとセットの descriptor 上限を確認する。配列長 16 の逆投影には投影画像を含めて 17 個の Storage Buffer descriptor が必要になる。
- [x] 全投影を事前配置できるようにする。入力が単一バッファの上限を超える場合は投影単位で区切り、`slice(i)` が対応する GPU 上の範囲を参照できるようにする。結果の読み戻しもブロック単位で行い、巨大な単一バッファを要求しない。
- [x] 小さなデータでブロック深さを強制し、単一ブロック、境界の前後、最後の端数、配列上限超過を検証する。転送の往復はビット単位で一致し、異なるコンテキストや不正な範囲は書き込み前に拒否されることを確認する。コマンド完了まで参照先を保持する。

## M3　Vulkan の演算を個別に検証する

既存の [Slang カーネル](../src/Reconstruction/Slang/FeldkampKernels.slang) と [Vulkan FFT](../src/Utils/VulkanFft.cpp) を再利用する。各オペレータは同じセッションにコマンドを記録する。

- [x] **WeightAndPad** — 画素中心での余弦重みと右側のゼロ埋めを検証する。入力を変えて繰り返し実行し、パディングを含む出力全体が上書きされることを確認する。
- [x] **ProjectionFilter** — 行方向 FFT、周波数応答の乗算、逆 FFT、左側のクロップを検証する。正規化係数 `1/nPad` は一度だけ適用する。現在の契約では `padded` に正規化済みの逆変換結果も必要になる。Vulkan の複素数作業領域から実部を反映し、`padded` と `filtered` の両方を直接 DFT・畳み込みと比較する。
- [x] **FdkBackprojection** — 幾何計算には全体の Z 座標、メモリアクセスにはブロック内の Z 座標を使う。`16×16×1` のワークグループ内でブロック番号を共通にする。距離重み、半画素補間、検出器の半開区間、非ゼロ初期値への加算、ブロック境界と端数タイルを検証する。
- [x] 演算ごとの許容誤差を既存テストと独立した計算結果に基づいて記録する。小規模な同一入力で分割の有無を切り替え、境界を含む全ボクセルを照合する。

## M4　共通レシピで FDK を完走させる

- [x] Vulkan セッションで入出力、重み、フィルタ係数、FFT 作業領域を準備し、ゼロ初期化したボリュームを `executeFdk()` に渡す。投影 `i` の角度 `2πi/N`、加算係数 `π/N`、投影順を維持する。
- [x] バッファ、パイプライン、FFT 計画を再利用する。演算間の依存関係は GPU 上で同期する。投影ループ内のホスト転送量と新規データバッファ確保回数がともにゼロで、演算ごとのホスト待機がないことを計測する。
- [x] M1 の全ケースで、表示・保存用の正規化前の FP32 出力がすべて有限であり、CPU 参照値との最大絶対誤差が **`1e-6` 未満**であることを確認する。ゼロ投影、入力変更後の再実行、形状変更も検証する。

## M5　性能、容量、対応環境を確認する

- [x] M1 と同じ入力・GPU・ビルド条件で新旧 Vulkan 版を比較する。ウォームアップ後の複数回の中央値、初期化を含む総時間、転送量、確保回数、ピークメモリを `docs/benchmarks/` に記録する。退行があれば原因と対応を記す。
- [x] 十分なメモリを持つ実機で、出力だけで 4 GiB になる 1024³ と、4 GiB を超えるケースを試す。全投影、作業領域、読み戻し領域も含めて必要量を見積もる。容量不足時の診断と、ブロック境界付近の値を確認する。
- [x] NVIDIA 環境で GPU、OS、ドライバー、機能、上限、テストの実行・スキップ・失敗を記録する。実測できた範囲だけを明示する。
- [ ] Apple Silicon 上の KosmicKrisp で同じ項目を確認する。MoltenVK の結果は別に記録する。

## M6　製品を Vulkan に一本化する

M4 の精度基準を満たし、M5 の結果からサポート範囲と既知の制約を明示できた段階で切り替える。

- [x] C++ の `Feldkamp` と CLI を同じ Vulkan 実行経路へ接続する。フィルタ、デバイス、SPIR-V の指定方法を明記する。Vulkan 未検出時、機能不足時、廃止したバックエンド指定時は理由を返す。
- [x] CPU・CUDA の公開バックエンド、演算別の選択設定、旧 Vulkan の重複ループを整理する。既存クラスや CLI の互換性が変わる箇所と移行例を README に記載する。
- [x] 製品のビルド、プリセット、CI、配布物から CUDA Toolkit、NVRTC、PTX、cuFFT への依存を外す。CPU 参照実装はテスト専用ターゲットに限定する。
- [x] 公開ヘッダを使う最小アプリと CLI の両方で FDK を実行する。GPU なしの CPU 参照テストと、実機での Vulkan 回帰テストを独立して実行できることを確認する。
- [ ] CUDA Toolkit がインストールされていない環境でクリーンビルドを確認する。

### M6 の検証記録

- Linux の Release ビルドで `nvcc` を PATH から外し、CMake の CUDAToolkit 検出を禁止した。ホストには CUDA のインストールがある。コンパイルコマンドと共有ライブラリの依存先に CUDA 関連の参照はなかった。
- NVIDIA GeForce RTX 3080 Laptop GPU と Mesa Lavapipe で各 194 件合格。公開ヘッダを使用する最小アプリ、廃止した CLI 設定とドライバー未検出の診断を含む。`LIBCBCT_REFERENCE_ONLY=ON` の独立ビルドではドライバーなしで 6 件合格。
- CLI で 17×19 の 16 ビット TIFF 7 枚を 17³ に再構成した。既定設定と Shepp-Logan・デバイス・SPIR-V ディレクトリの明示指定は同一の出力だった。Ram-Lak では異なる出力となり、各ファイルは 9,826 バイトだった。
- [FDK レシピ](../src/Reconstruction/detail/FdkRecipe.h)で投影順を保ち、角度を `(-π, π]` に収めて倍精度で計算し、最後に単精度へ変換する。符号付き矩形入力の FP64 参照に対する最大絶対誤差は NVIDIA で Ram-Lak が 1.17002e-6 から 5.55035e-7、Shepp-Logan が 8.84117e-7 から 4.32259e-7 に改善した。合格基準は引き続き 1e-6 未満。
- Physical macOS and Windows machines each passed all 194 tests and reconstructed real projection data before the preview and FetchContent changes. [CI for `5868c71`](https://github.com/tatsy/libcbct/actions/runs/50966300319) passed, but each macOS job and the Windows job skipped 38 Vulkan tests.

### PR #1 verification

- The projection loop now submits up to 16 views per batch, with at most two batches in flight. Each completed batch advances progress and adds one fence wait. The earlier zero-wait measurements describe the original single submission.
- On Linux, all 195 tests passed on both NVIDIA and Lavapipe. The 27 operator and FDK contract tests also passed with Vulkan synchronization validation enabled on NVIDIA. The 1024- and 1025-slice tests passed with maximum absolute errors of 1.20e-8 and 1.21e-8 respectively.
- On Lavapipe, 180 and 720 views produced 12 and 45 progress updates respectively. Neither case transferred data or allocated new data buffers inside the projection loop.

## M7 — Compact real FFTs

- [x] Reuse the radix-2 stages for batched R2C and C2R transforms. Store `N/2 + 1` complex bins per row and apply the inverse normalization once in the FDK filter.
- [x] Check the spectrum against an FP64 DFT, verify long-row round trips and update workspace estimates.

## M8 — Siddon forward projection

- [x] Integrate finite source-to-pixel-center rays on the session's Vulkan device. Overwrite each view, including missed rays.
- [x] Compare physical path lengths with an independent FP64 reference and check the detector convention against `vox2pix`.

## M9 — Siddon adjoint

- [x] Accumulate the unweighted transpose using the same path lengths and core 32-bit integer atomics.
- [x] Verify the inner-product identity, including grazing rays across Z block boundaries, and document [periodic synchronization](../README.md#siddon-projection-and-adjoint) for multi-view loops.
