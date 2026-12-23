// One thread traces one detector ray through a single Z block. The forward
// and transpose operations consume exactly the same voxel intersections.
struct SiddonParameters {
    RWStructuredBuffer<uint> volume;
    RWStructuredBuffer<float> projection;
    int2 detSize;
    int3 volSize;
    int firstZ;
    int endZ;
    uint sliceStride;
    int adjoint;
    float2 rotation;
    float2 pixelStep;
    float spacing;
    float sourceDistance;
    float detectorDistance;
};

// Half-open slabs give a parallel ray on a shared face to just one voxel.
bool clipAxis(float origin, float direction, float lo, float hi, inout float enter, inout float leave) {
    if (direction == 0.0f) return origin >= lo && origin < hi;
    float a = (lo - origin) / direction;
    float b = (hi - origin) / direction;
    enter = max(enter, min(a, b));
    leave = min(leave, max(a, b));
    return enter < leave;
}

float nextPlane(int cell, float gridMin, float origin, float direction, float leave) {
    if (direction == 0.0f) return leave;
    float plane = gridMin + float(cell + (direction > 0.0f ? 1 : 0));
    return (plane - origin) / direction;
}

// Use core 32-bit integer atomics so the transpose works without float
// atomics. Compare bit patterns, including when the observed value is NaN.
void addVoxel(RWStructuredBuffer<uint> volume, uint index, float value) {
    uint expected = 0;
    [loop]
    for (;;) {
        uint observed;
        InterlockedCompareExchange(volume[index], expected, asuint(asfloat(expected) + value), observed);
        if (observed == expected) return;
        expected = observed;
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void siddonKernel(uint3 threadID : SV_DispatchThreadID, uniform SiddonParameters params) {
    if (any(threadID.xy >= uint2(params.detSize))) return;
    uint pixel = threadID.y * uint(params.detSize.x) + threadID.x;
    bool adjoint = params.adjoint != 0;
    if (!adjoint && params.firstZ == 0) params.projection[pixel] = 0.0f;

    // Parameterize in voxel units around the isocenter plane to avoid
    // subtracting two large source distances for short intersections.
    float2 uv = (float2(threadID.xy) + 0.5f - 0.5f * float2(params.detSize)) * params.pixelStep;
    float c = params.rotation.x;
    float s = params.rotation.y;
    float3 origin = float3(s * uv.x, c * uv.x, uv.y);
    float2 slope = uv / params.sourceDistance;
    float3 direction = float3(c + s * slope.x, -s + c * slope.x, slope.y);
    // Rotation preserves length. Use the unrotated direction to avoid
    // rounding the length of the central ray at oblique views.
    float scale = params.spacing * sqrt(1.0f + dot(slope, slope));
    float enter = -params.sourceDistance;
    float leave = params.detectorDistance;
    float3 lo = -0.5f * float3(params.volSize);
    if (!clipAxis(origin.x, direction.x, lo.x, -lo.x, enter, leave)) return;
    if (!clipAxis(origin.y, direction.y, lo.y, -lo.y, enter, leave)) return;
    if (!clipAxis(origin.z, direction.z, lo.z + params.firstZ, lo.z + params.endZ, enter, leave)) return;

    int3 first = int3(0, 0, params.firstZ);
    int3 end = int3(params.volSize.xy, params.endZ);
    int3 cell = clamp(int3(floor(origin + enter * direction - lo)), first, end - 1);
    float3 next;
    [unroll]
    for (int axis = 0; axis < 3; ++axis) {
        // A grazing ray can round onto a face it has not crossed yet,
        // especially when restarting inside the grid at a Z block boundary.
        // Check the entry face with the same plane times used for traversal.
        int previous = cell[axis] - int(sign(direction[axis]));
        if (previous >= first[axis] && previous < end[axis] &&
            nextPlane(previous, lo[axis], origin[axis], direction[axis], leave) > enter) {
            cell[axis] = previous;
        }
        next[axis] = nextPlane(cell[axis], lo[axis], origin[axis], direction[axis], leave);
    }

    float sum = 0.0f;
    float sample = adjoint ? params.projection[pixel] : 0.0f;
    [loop]
    while (all(cell >= first) && all(cell < end)) {
        float stop = min(leave, min(next.x, min(next.y, next.z)));
        if (stop > enter) {
            uint index = uint(cell.z - params.firstZ) * params.sliceStride + uint(cell.y * params.volSize.x + cell.x);
            float distance = (stop - enter) * scale;
            if (adjoint) {
                addVoxel(params.volume, index, distance * sample);
            } else {
                sum += distance * asfloat(params.volume[index]);
            }
        }
        if (stop >= leave) break;
        // Advance all tied axes on edges and corners. Recompute from the
        // integer plane index to avoid drift along long rays.
        [unroll]
        for (int axis = 0; axis < 3; ++axis) {
            if (next[axis] <= stop) {
                cell[axis] += direction[axis] > 0.0f ? 1 : -1;
                next[axis] = nextPlane(cell[axis], lo[axis], origin[axis], direction[axis], leave);
            }
        }
        enter = max(enter, stop);
    }
    if (!adjoint) params.projection[pixel] += sum;
}
