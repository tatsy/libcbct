# Vulkan 版 FDK の共通レシピ検証（M4・M5）

2026-12-21〜22 に [M1 の計測](vulkan-fdk-baseline.md)と同じ Linux 実機で測定した。[共通レシピ](../../src/Reconstruction/detail/FdkRecipe.h)を呼ぶ入口は [VulkanExecutionSession::reconstructFdk](../../src/Reconstruction/VulkanOperators.cpp)。M5 では `FeldkampVulkan` と CLI に旧経路を残して比較した。M6 の検証結果は[マイルストーン](../vulkan-fdk-milestones.md#m6-の検証記録)を参照。

| 環境 | 通常の再構成 | 4 GiB と 4 GiB 超 |
|---|---|---|
| Ubuntu 24.04.5 x86_64 / NVIDIA GeForce RTX 3080 Laptop GPU 16 GiB / 580.196.07 | 両フィルタで合格 | 2 ケースとも合格 |
| macOS / Apple M4 Pro（ログ上のデバイス名、ICD 未確認） | 両フィルタで合格 | 2 ケースとも合格 |

macOS の提供ログでは KosmicKrisp と MoltenVK のどちらで実行したか特定できない。以下は M5 の計測値で、M6 の角度計算変更前の結果。投影ループ内の転送、バッファ確保、ホスト待ちは全ケースで 0 だった。

| 入力 | フィルタ | 共通レシピ ms | 同一セッション再利用 ms | 最大絶対誤差 |
|---|---|---:|---:|---:|
| 球体 | Ram-Lak | 32.277 | 25.981 | 8.82156e-8 |
| 球体 | Shepp-Logan | 31.347 | 25.943 | 6.98659e-8 |
| 矩形 | Ram-Lak | 9.376 | 5.133 | 2.74726e-7 |
| 矩形 | Shepp-Logan | 9.185 | 4.832 | 2.26289e-7 |

大容量テストは深さ 1024 と 1025 で全ボクセルが有限だった。256 スライス単位の境界を確認し、各スライスの中央 2 行で測った最大絶対誤差はそれぞれ 9.19173e-9、9.55169e-9。

## 数値精度と時間

Release、GCC 13.3、OpenMP 無効、Vulkan SDK 1.4.370.0、CUDA 12.0。球体は 128×128×180 → 64³、矩形は 17×19×7 → 17×19×5。入力生成と比較を計測区間から外し、ウォームアップ 1 回に続く 5 回の全体時間の中央値を示す。下表は M1 と同じ CUDA + Vulkan ビルドで、計測全体を通じてセッションを保持する変更を入れる前の比較。旧版も再計測した。

| 入力 | フィルタ | M1 旧版 ms | 今回の旧版 ms | 共通レシピ ms | 同一セッション再利用 ms | 共通レシピの最大絶対誤差 |
|---|---|---:|---:|---:|---:|---:|
| 球体 | Ram-Lak | 499.298 | 505.151 | 217.415 | 44.734 | 1.19446e-7 |
| 球体 | Shepp-Logan | 323.008 | 324.365 | 217.520 | 44.249 | 1.04030e-7 |
| 矩形 | Ram-Lak | 179.412 | 180.780 | 178.001 | 5.022 | 4.28218e-7 |
| 矩形 | Shepp-Logan | 179.760 | 179.989 | 178.675 | 5.004 | 3.54607e-7 |

- 旧版と共通レシピの時間にはデバイス生成・終了、パイプライン作成、転送、再構成、同期を含む。再利用列ではデバイスを保持し、各回で演算子と作業領域を準備する。矩形のような小規模入力ではデバイス初期化の影響が大きい。
- [独立した CPU 参照計算](../../tests/FdkReference.h)と表示用正規化前の FP32 全ボクセルを全 6 回で照合した。すべて有限で、最大絶対誤差は旧版と同じく `1e-6` 未満。ゼロ入力は全要素が 0。入力変更時は 1.23126e-7 以下、形状変更時は 1.61642e-8 以下だった。
- 両フィルタとも、`executeFdk()` 前後の差分で **転送 0 バイト、データバッファ確保 0 回、ホスト待機 0 回**。この区間ではコマンドを記録する。ゼロ初期化から初回読み戻しまで同じバッチを使い、GPU 上のメモリバリアで演算の順序を保つ。ドライバーの記録用メモリや descriptor pool の追加はデータバッファ確保に含めない。

### ドライバーをロードしたまま再計測

Vulkan 専用ビルドでは、同一プロセスで Vulkan インスタンスの作成と破棄を繰り返すと、矩形ケースの開始時に NVIDIA の `libnvidia-tls` が静的 TLS 領域を確保できず、ローダーがドライバーを見失った。現在のベンチマークでは、再利用列のセッションを全ケースの終了まで保持する。この条件で両ビルドとも最後まで実行できた。ライブラリ側でドライバーを常駐させる変更は加えていない。アプリケーションでも連続処理には同じセッションを再利用できる。

下表の旧版と新規セッション列は、ドライバーをロードした状態から毎回 Vulkan インスタンスと論理デバイスを作り、終了処理までを計測した。上表とドライバーのロード条件が異なるため、速度差は同じ行の旧版と共通レシピで比較する。誤差とバッファ数は両ビルドで上表の計測時と同じだった。

| ビルド | 入力 | フィルタ | 旧版 ms | 共通レシピ、新規セッション ms | 共通レシピ、同一セッション ms |
|---|---|---|---:|---:|---:|
| Vulkan | 球体 | Ram-Lak | 385.929 | 220.522 | 76.667 |
| Vulkan | 球体 | Shepp-Logan | 381.944 | 219.675 | 76.005 |
| Vulkan | 矩形 | Ram-Lak | 159.359 | 154.804 | 8.546 |
| Vulkan | 矩形 | Shepp-Logan | 158.951 | 156.772 | 8.513 |
| CUDA + Vulkan | 球体 | Ram-Lak | 392.530 | 139.304 | 44.712 |
| CUDA + Vulkan | 球体 | Shepp-Logan | 243.736 | 138.434 | 44.092 |
| CUDA + Vulkan | 矩形 | Ram-Lak | 102.316 | 99.716 | 4.926 |
| CUDA + Vulkan | 矩形 | Shepp-Logan | 101.689 | 99.835 | 4.959 |

## 転送とメモリ

単位はバイト。旧版は M1 の記録。バッファ数は一時バッファを含む確保回数。ピーク要求量は同時に生存する論理バッファの合計にスライスのアラインメントと転送用領域を含めた値。VMA 列はすべての作業領域を確保した時点の割り当て実測値から呼び出し前の値を引いたもの。VMA の未使用予約領域、ドライバー内部、ホスト側の入出力は除外した。

| 入力 | 経路 | アップロード | 読み戻し | バッファ数 | ピーク要求量 | ピーク VMA | ホスト待機回数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 球体 | 旧版 | 11,863,040 | 1,048,576 | 12 | 3,082,240 | 3,082,240 | 182 |
| 球体 | 共通レシピ | 11,863,040 | 1,048,576 | 12 | 14,681,092 | 14,681,104 | 15 |
| 矩形 | 旧版 | 10,592 | 6,460 | 12 | 44,212 | 44,240 | 9 |
| 矩形 | 共通レシピ | 10,620 | 6,480 | 12 | 49,196 | 49,216 | 5 |

旧版の待機回数はコード上の初期化 1 回、各投影 1 回、読み戻し 1 回から算出。共通レシピでは重みと応答の転送で 2 回、入力転送で球体 12 回・矩形 2 回、読み戻しで 1 回を実測した。矩形の転送増は 1 枚 1,292 バイトを 1,296 バイトにそろえるためのパディングによる。

全投影をデバイスに常駐させる分、ピークメモリは増えた。球体で入力全体と同じ大きさの転送領域を用意した初版は 25,428,996 バイトを要求した。入力を投影単位でまとめて事前転送し、読み戻し用の領域を兼用して 14,681,092 バイトに抑えた。転送領域は出力 1 ブロックと入力 1 枚の大きい方を採る。

## 容量と境界

NVIDIA 実機で `shaderStorageBufferArrayDynamicIndexing` は有効。Storage Buffer descriptor の実効上限は 1,048,576 個、範囲は 4,294,967,295 バイト、単一確保上限は 4,292,870,144 バイト、オフセットのアラインメントは 16 バイト。ワークグループ当たり最大 1,024 invocation。固定長 16 要素、1 ブロック最大 1 GiB、16×16×1 の設定で検証した。

[大容量テスト](../../tests/benchmark_fdk_gpu.cpp)は 8×8 の縦方向に値が変わる 2 投影と Ram-Lak を使う。容量とインデックスの検証用で、実撮影データの性能は測定していない。全ボクセルの有限性を検査し、**すべての Z スライスの中央 2 行**を FP64 と比較した。X 幅でボクセル間隔が決まるため、Y を 1,024 から 2 に縮めても中央 2 行の物理座標は同じになる。

| 出力 | 出力バイト数 | ブロック数 | ピーク VMA | 有限な要素数 | CPU 比較点数 | 最大絶対誤差 |
|---|---:|---:|---:|---:|---:|---:|
| 1024³ | 4,294,967,296 | 4 | 5,368,712,784 | 1,073,741,824 | 2,097,152 | 1.20151e-8 |
| 1024×1024×1025 | 4,299,161,600 | 5 | 5,372,907,088 | 1,074,790,400 | 2,099,200 | 1.21155e-8 |

- どちらも入力 512 バイト、係数を含む作業領域 3,140 バイト、転送用 1,073,741,824 バイト。ホストではこれとは別に入力と出力を保持する。読み戻し後に作る CPU 比較用の配列は約 16 MiB。
- ブロックの深さは 256。Z が 256、512、768 の前後に加え、後者では 4 GiB 境界をまたぐ Z=1023 と 1024 を検証した。中央の値はそれぞれ 0.0234006 と 0.0234128。Vulkan 検証レイヤー有効時も両ケースで警告・エラーなし。
- [事前検査のテスト](../../tests/test_vulkan_operators.cpp)では、1024×1024×4097 に必要な 17 ブロックを上限 16 とともに報告した。仮想的な巨大入力には要求 140,737,490,125,828 バイトとデバイスローカルヒープの合計 17,179,869,184 バイトを報告した。どちらもデータバッファを確保する前に拒否した。ヒープの合計は空き容量を保証しない。実際に確保できた最大の出力は上表の 1025 スライスまで。

## 回帰テスト

| Release 構成 | 合格 | スキップ | 失敗 |
|---|---:|---:|---:|
| CPU + CUDA + Vulkan | 229 | 0 | 0 |
| CPU + Vulkan | 217 | 0 | 0 |
| CPU | 185 | 0 | 0 |

別途、Vulkan のドライバーを見つけられない設定で `--device` が理由を表示して 77 を返し、レシピ比較テスト 2 件がスキップとなることを確認した。この確認は実機の合格数に含めていない。

## macOS

The tables above describe the M4 and M5 builds. The current recipe submits
up to 16 views at a time and waits once per batch. Use the checks below for
new runs.

### Build

Run these commands from the repository root with Ninja, the Vulkan SDK and
Slang installed. To switch between KosmicKrisp and MoltenVK, link against the
Vulkan loader. Linking directly to MoltenVK prevents ICD selection at runtime.

```sh
cmake --preset macos-release
cmake --build --preset macos-release
cmake --build --preset macos-release --target cbct_fdk_gpu_benchmark
grep '^Vulkan_LIBRARY:' build/macos-release/CMakeCache.txt
```

### Verify each driver

Run the function below with a label and the absolute path to the driver's ICD
manifest. It saves the environment, device limits, tests and measurements in
`build/macos-release/check-<label>`. Run the large volume test separately.

```sh
check_libcbct_vulkan() (
    build=build/macos-release
    out="$build/check-$1"
    bench="$build/bin/cbct_fdk_gpu_benchmark"
    test -f "$2" || { echo "Missing ICD manifest: $2"; exit 2; }
    mkdir -p "$out" || exit 1
    unset VK_ICD_FILENAMES
    export VK_DRIVER_FILES="$2"
    {
        sw_vers
        uname -m
        sysctl hw.memsize
        git rev-parse HEAD
        git status --short
        echo "$VK_DRIVER_FILES"
        cat "$VK_DRIVER_FILES"
        grep '^Vulkan_LIBRARY:' "$build/CMakeCache.txt"
        if command -v vulkaninfo >/dev/null; then vulkaninfo --summary; fi
    } >"$out/environment.log" 2>&1

    "$bench" --device >"$out/device.log" 2>&1
    probe=$?
    cat "$out/device.log"
    echo "device=$probe" >"$out/status.log"
    ctest --test-dir "$build" -C Release --output-on-failure --output-junit "$PWD/$out/ctest.xml" \
        >"$out/ctest.log" 2>&1
    suite=$?
    tail -n 12 "$out/ctest.log"
    "$build/bin/cbct_tests" --gtest_filter='VulkanOperators.*' \
        --gtest_output="json:$out/operators.json" >"$out/operators.log" 2>&1
    ops=$?
    echo "ctest=$suite operators=$ops" >>"$out/status.log"
    tail -n 8 "$out/operators.log"
    if [ "$suite" -ne 0 ] || [ "$ops" -ne 0 ]; then exit 1; fi
    if [ "$probe" -ne 0 ]; then exit "$probe"; fi

    "$bench" >"$out/progress.log" 2>"$out/times.csv"
    timing=$?
    "$bench" --estimate >"$out/estimate.log" 2>&1
    estimate=$?
    echo "benchmark=$timing estimate=$estimate" >>"$out/status.log"
    cat "$out/status.log" "$out/estimate.log"
    if [ "$timing" -ne 0 ]; then exit "$timing"; fi
    exit "$estimate"
)
```

```sh
check_libcbct_vulkan kosmickrisp /absolute/path/to/kosmickrisp-icd.json
check_libcbct_vulkan moltenvk /absolute/path/to/moltenvk-icd.json
```

- Check the GPU, driver and device limits in `environment.log` and `device.log`. FDK requires dynamic indexing of storage buffer arrays, at least 17 storage buffer descriptors per compute stage and set, and 16 × 16 × 1 workgroups.
- Check `ctest.xml` and `operators.json` for skipped tests as well as failures. A successful GoogleTest exit can include skipped cases. The benchmark exits with 0 on success, 77 for an unavailable device or feature, and 1 for a validation or execution failure.
- In `times.csv`, check all four fixtures for both `VulkanRecipe` and `VulkanRecipeSameDevice`. Require `max_abs_error < 1e-6`, zero `loop_transfer_bytes` and zero `loop_buffers`. Expect 12 `loop_host_waits` for 180 views and 1 for 7 views.
- The `--estimate` mode checks capacity without allocating the data buffers. Record capacity limits separately from the small reconstruction results.

### Optional large volume test

Before running, add `peakBufferBytes`, `hostInput` and `hostOutput` from
`estimate.log`. Allow extra space for the OS and driver. With 1 GiB blocks
on a unified memory system, the test needs about 9 GiB plus that margin.

```sh
build=build/macos-release
VK_DRIVER_FILES=/absolute/path/to/kosmickrisp-icd.json \
    "$build/bin/cbct_fdk_gpu_benchmark" --large >"$build/check-kosmickrisp/large.log" 2>&1
echo "large=$?" >>"$build/check-kosmickrisp/status.log"
cat "$build/check-kosmickrisp/large.log"
```

For MoltenVK, change both the manifest path and the output directory.
Check for a `PASS` line at each depth (1024 and 1025) and record the boundary
values, number of comparisons and maximum absolute error.
