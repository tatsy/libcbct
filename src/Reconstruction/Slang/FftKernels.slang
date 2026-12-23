// Batched radix-2 FFT for the power-of-two padded detector rows.
// One invocation owns each butterfly; separate dispatches provide stage barriers.

struct FftPrepareRealParameters {
    StructuredBuffer<float> padded;
    RWStructuredBuffer<float2> spectrum;
    int length;
    int detHeight;
    int bitCount;
    int packed;
};

struct FftPrepareComplexParameters {
    StructuredBuffer<float2> input;
    RWStructuredBuffer<float2> output;
    int length;
    int detHeight;
    int bitCount;
};

struct FftStageParameters {
    RWStructuredBuffer<float2> spectrum;
    int length;
    int detHeight;
    int halfSpan;
    int inverse;
};

[shader("compute")]
[numthreads(16, 16, 1)]
void fftPrepareRealKernel(uint3 threadID : SV_DispatchThreadID, uniform FftPrepareRealParameters params) {
    if (threadID.x >= uint(params.length) || threadID.y >= uint(params.detHeight)) return;
    // A packed two-sample row has a single complex value and zero index bits.
    uint reversed = reversebits(threadID.x) >> ((32 - params.bitCount) & 31);
    uint row = threadID.y * uint(params.length);
    uint i = row + threadID.x;
    if (params.packed != 0) {
        params.spectrum[row + reversed] = float2(params.padded[2 * i], params.padded[2 * i + 1]);
    } else {
        params.spectrum[row + reversed] = float2(params.padded[i], 0.0f);
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void fftPrepareComplexKernel(uint3 threadID : SV_DispatchThreadID, uniform FftPrepareComplexParameters params) {
    if (threadID.x >= uint(params.length) || threadID.y >= uint(params.detHeight)) return;
    uint reversed = reversebits(threadID.x) >> (32 - params.bitCount);
    uint row = threadID.y * uint(params.length);
    params.output[row + reversed] = params.input[row + threadID.x];
}

// cos(pi*k/m), sin(pi*k/m) for 0 <= k < m. Fold before converting
// to float to keep angles small and the axis-aligned phases exact.
float2 fftPhase(uint k, uint m) {
    uint j = min(k, m - k);
    bool exchange = j > m / 4;
    uint index = exchange ? m / 2 - j : j;
    float s, c;
    sincos(3.14159265358979323846f * float(index) / float(m), s, c);
    float2 phase = exchange ? float2(s, c) : float2(c, s);
    // One Newton correction towards unit length limits gain drift from
    // approximate sincos results over many consecutive butterflies.
    phase += phase * (0.5f - 0.5f * dot(phase, phase));
    return float2(k > m / 2 ? -phase.x : phase.x, phase.y);
}

float2 complexProduct(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void fftStageKernel(uint3 threadID : SV_DispatchThreadID, uniform FftStageParameters params) {
    if (threadID.x >= uint(params.length / 2) || threadID.y >= uint(params.detHeight)) return;
    uint j = threadID.x % uint(params.halfSpan);
    uint group = threadID.x / uint(params.halfSpan);
    uint first = threadID.y * uint(params.length) + group * uint(2 * params.halfSpan) + j;
    uint second = first + uint(params.halfSpan);
    float2 phase = fftPhase(j, uint(params.halfSpan));
    float cosine = phase.x;
    float sine = params.inverse != 0 ? phase.y : -phase.y;
    float2 a = params.spectrum[first];
    float2 b = params.spectrum[second];
    float2 rotated = complexProduct(float2(cosine, sine), b);
    params.spectrum[first] = a + rotated;
    params.spectrum[second] = a - rotated;
}

struct FftRealSpectrumParameters {
    StructuredBuffer<float2> input;
    RWStructuredBuffer<float2> output;
    int halfLength;
    int detHeight;
    int bitCount;
    int inverse;
};

// Split the FFT of even + i*odd samples into real-input frequencies, or
// merge the frequencies directly into bit-reversed inverse butterflies.
[shader("compute")]
[numthreads(16, 16, 1)]
void fftRealSpectrumKernel(uint3 threadID : SV_DispatchThreadID, uniform FftRealSpectrumParameters params) {
    uint k = threadID.x;
    uint m = uint(params.halfLength);
    if (k >= m || threadID.y >= uint(params.detHeight)) return;
    bool inverse = params.inverse != 0;
    uint src = threadID.y * (inverse ? m + 1 : m);
    uint dst = threadID.y * (inverse ? m : m + 1);
    float2 a = params.input[src + k];
    if (k == 0) {
        if (inverse) {
            float nyquist = params.input[src + m].x;
            params.output[dst] = float2(a.x + nyquist, a.x - nyquist);
        } else {
            params.output[dst] = float2(a.x + a.y, 0.0f);
            params.output[dst + m] = float2(a.x - a.y, 0.0f);
        }
        return;
    }
    float2 b = params.input[src + m - k] * float2(1.0f, -1.0f);
    float2 phase = fftPhase(k, m);
    float2 w = float2(-phase.y, inverse ? phase.x : -phase.x);
    float2 value = a + b + complexProduct(w, a - b);
    if (inverse) {
        // Keep the factor of two so the unnormalized inverse scales by N.
        uint reversed = reversebits(k) >> (32 - params.bitCount);
        params.output[dst + reversed] = value;
    } else {
        params.output[dst + k] = 0.5f * value;
    }
}

struct ResolveFilteredParameters {
    StructuredBuffer<float> padded;
    RWStructuredBuffer<float> filtered;
    int length;
    int detWidth;
    int detHeight;
};

// The ramp response already includes the inverse normalization.
[shader("compute")]
[numthreads(16, 16, 1)]
void resolveFilteredKernel(uint3 threadID : SV_DispatchThreadID, uniform ResolveFilteredParameters params) {
    if (threadID.x >= uint(params.detWidth) || threadID.y >= uint(params.detHeight)) return;
    uint index = threadID.y * uint(params.length) + threadID.x;
    params.filtered[threadID.y * uint(params.detWidth) + threadID.x] = params.padded[index];
}
