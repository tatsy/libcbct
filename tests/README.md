# Regression tests

## Independent reference and Vulkan operators

`cbct_reference_tests` uses the test-only FP64 spatial convolution and
backprojection in [FdkReference.h](FdkReference.h). It runs without linking
the product library. [M1 measurements](../docs/benchmarks/vulkan-fdk-baseline.md)
include the fixed inputs, end-to-end errors and the opt-in benchmark command.

With a Release Vulkan test build, run the operator tests separately from
the complete FDK tests. Check the GoogleTest summary for device skips.

```sh
cmake --build build/vulkan --config Release --target cbct_reference_tests cbct_tests --parallel
build/vulkan/bin/cbct_reference_tests
build/vulkan/bin/cbct_tests --gtest_filter='VulkanKernelTest.*:VulkanOperators.*' --gtest_output=json:vulkan-operators.json
```

[test_vulkan_operators.cpp](test_vulkan_operators.cpp) forces small block depths
to exercise the same descriptor array as the single-block path. Tests check
all 16 slots, an incomplete last block, rejection of a 17th volume block,
unaligned logical planes, multiple descriptor pools and resource retention.
Sinograms can exceed 16 blocks because each dispatch binds only its input plane.

### Compact FFT and Siddon checks

`VulkanKernelTest` compares the compact spectrum with a direct FP64 DFT
for lengths 2 through 1024, including constant and alternating rows.
For each unnormalized component the allowed error is the larger of
`1e-5` absolute and `1e-6` relative. The normalized round trip uses a
`1e-6` absolute tolerance on the DFT fixtures. A longer round trip checks
19 rows of signed samples in `[-1, 1]` at lengths 2048 through 16384 with
a `2e-6` absolute bound. A separate inverse test supplies nonzero imaginary
parts at DC and Nyquist.

[SiddonReference.h](SiddonReference.h) intersects each source-to-detector
segment with every voxel box in FP64. The independent reference target
checks analytic paths. The Vulkan suite compares both directions with
the reference on signed data at five angles, with unequal detector pitches
and volume block depths of 1, 2 and the full depth. Maximum absolute
errors for the projection, adjoint and the difference between the inner
products `<Ax, y>` and `<x, Aᵀy>` must each be below `1e-6` on this fixture.
Other tests cover shared faces, simultaneous plane crossings, segment
endpoints, updates from multiple workgroups and rejected inputs. A grazing
ray checks the inner products with different forward and adjoint block
depths. An off-center voxel checks detector axes and rotation against
`vox2pix` to within a quarter pixel at five angles.

### FDK operator measurements

Maximum absolute errors for the 17 × 19 detector on the M1 machine are
recorded in the JSON test properties. Thresholds follow the CPU weighting
and filter tests and the FDK precision target. All values must be finite.

| Output | Independent comparison | Required error | Observed maximum |
|---|---|---:|---:|
| Weighted pixels | Pixel-center cosine | < 2e-7 | 1.70517e-8 |
| Ram-Lak full inverse | Direct DFT | < 1e-6 | 4.52911e-8 |
| Ram-Lak crop | Spatial convolution | < 1e-6 | 5.02228e-8 |
| Shepp-Logan full inverse | Direct DFT | < 1e-6 | 4.10107e-8 |
| Shepp-Logan crop | Spatial convolution | < 1e-6 | 4.47559e-8 |
| Two weighted backprojections into a nonzero volume | FP64 backprojection | < 1e-6 | 5.47797e-8 |

Transfers must preserve every bit. Padding must be zero after weighting.
The crop must equal the corresponding inverse values exactly. The backprojection
test compares every output voxel for depths 5, 2 and 1 on the same device.

The same suite runs the complete Vulkan recipe on the fixed inputs and
checks for zero transfers and data buffer allocations inside the projection loop.
Expect one host fence wait per batch of up to 16 views, including the last
partial batch. The 16, 17, 32 and 33 view cases check the progress display
and compare the full reconstruction to the independent FP64 reference.
It also tests a zero sinogram, new data and a changed geometry on one session.
For timing and opt-in capacity checks, use the [M4/M5 results and macOS instructions](../docs/benchmarks/vulkan-fdk-operators.md).

```sh
cmake --build build/vulkan --config Release --target cbct_fdk_gpu_benchmark --parallel
build/vulkan/bin/cbct_fdk_gpu_benchmark --device
build/vulkan/bin/cbct_fdk_gpu_benchmark --estimate
build/vulkan/bin/cbct_fdk_gpu_benchmark >progress.log 2>times.csv
```

Only run `cbct_fdk_gpu_benchmark --large` when the estimates fit with room
for the host result and driver. It checks all output values for finiteness
and compares the middle two rows of every slice to the independent reference.
The two volumes are reconstructed sequentially. No large test runs in CTest.

## FDK numerical contracts

Run the Vulkan public API and sampling checks with

```sh
ctest --test-dir build/vulkan -C Release -R 'FdkContracts|FdkSamplingContracts' --output-on-failure
```

`FdkReference.h` supplies a small double-precision
oracle based on direct spatial convolution and explicit geometric formulas. It
does not call the production FFT, filter, projection, or interpolation helpers.
Keep this oracle independent when the production implementation changes. Its
per-projection filtering and additive backprojection functions can also supply
expected values for future operator tests. It is intended for small, valid
fixtures, not arbitrary user inputs or reconstruction performance measurements.

Both ramp filters are covered. The tests check:

- Every frequency bin, including DC and Nyquist, against a direct DFT, with no
  inverse-FFT normalization included in the public ramp response.
- Pixel-center cosine weights with unequal detector pitches, and bilinear
  interpolation/extrapolation at all four half-pixel borders.
- A rectangular 17x19 detector, seven ordered views, asymmetric signed data,
  output shape, input preservation, and finite values. The maximum absolute
  difference from the independent FDK oracle must be below `1e-6`.
- Edge impulses and distinct rows, exercising zero extension, filtering, and
  cropping through the complete reconstruction path.
- An analytic isocenter value and `pi/N` scaling for one, two, and seven views.
- Detector-domain lower-edge inclusion, upper-edge exclusion, and zero output
  outside the detector.
- Additive contributions with projection slots retained, including zero views
  after nonzero views, and repeat calls with changed dimensions and geometry.

## Utility test workflow

Build the normal test targets, then run CTest (replace `build/vulkan` with your
configured build directory):

```sh
cmake --build build/vulkan --config Release
ctest --test-dir build/vulkan -C Release --output-on-failure
```

The `cbct_tests` target compiles the API contracts in `contracts/`. A failed
`static_assert` stops the build. The two `vec_constexpr_*.cpp` files contain
only compile-time checks. CTest discovers the remaining runtime checks as
individual GoogleTest cases.
For Windows, use the project's test preset to inherit its DLL search path.

Run an individual group while implementing a fix:

```sh
ctest --test-dir build/vulkan -C Release -R '^VectorGeometry' --output-on-failure
ctest --test-dir build/vulkan -C Release -R 'CheckedSize|ParseNumber|SettingsNumbers' --output-on-failure
```

## Utility API contracts

| Test group | Required behavior |
| --- | --- |
| `vec_constexpr_constructors.cpp` | Default, broadcast, converting, and component constructors, copy assignment, and both indexing overloads work in constant evaluation for dimensions 2, 3, and 4. |
| `vec_constexpr_arithmetic.cpp` | Component-wise vector arithmetic, unary minus, equality, and inequality work in constant evaluation. |
| `ScalarLeft` | All four scalar-left operations support dimensions 2, 3, and 4, preserve operand order, and promote the result type. |
| `MixedCompound` | Compound assignment accepts a scalar of a different arithmetic type, retains the left vector's element type, and returns a reference to that vector. Integer results follow built-in compound assignment conversion rules. |
| `VectorGeometry` | Ordinary calls deduce the dimension of `dot`; `length` and nonzero `normalize` work for float and double vectors in all three dimensions. Double precision is retained. |
| `VolumeForEach` | The implementation accepts the value callbacks promised by its constraint, including a callback taking `float&&`. Empty volumes invoke no callbacks. |
| `DivRoundUp.*` (four integer types) | Nonnegative dividends and positive divisors work up to the maximum representable value without intermediate overflow. |
| `Volume.RejectsNegativeDimensionsEvenWithZeroExtent` | Construction and resize reject negative dimensions before conversion to `size_t`, including when another extent is zero. Rejected resize preserves the original data. |
| `SettingsNumbers.RejectsMalformed*` (two tests) | Existing numeric settings consume the entire string and reject empty, malformed, or out-of-range input. Defaults apply only to missing keys. |

The other tests cover each vector component, scalar promotion, assignment return
values, variadic size checks, numeric parsing, spans, zero extents, deep copying,
and resize exception safety. The original 55 CTest entries continue to pass.

`checkedProduct` validates every argument even if another is zero and checks each
intermediate product from left to right: `(max, 2, 0)` throws, while
`(0, max, 2)` succeeds. These tests preserve that existing contract.

Zero-vector normalization, invalid `divRoundUp` divisors, negative dividends,
and whitespace/NaN/infinity policy for numeric settings are deliberately left
unspecified by these tests. GPU execution is outside this test change.
