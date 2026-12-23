#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "Geometry/GeometryBase.h"

namespace libcbct::testing_utils {

// Independent FP64 reference for tiny grids. Intersect the finite source-to-
// detector segment with every voxel box in world space, in storage order.
// The callback receives nonzero entries of the projection matrix.
template <typename Visit>
void visitSiddonWeights(const Geometry &g, double theta, Visit visit) {
    const double c = std::cos(theta), s = std::sin(theta);
    const auto &d = g.detSize;
    const auto &v = g.volSize;
    const double spacing = double(d.x) * g.pixSize.x * g.sod / (double(g.sdd) * v.x);
    const std::array source{ -g.sod * c, g.sod * s, 0.0 };
    for (int j = 0; j < d.y; ++j) {
        for (int i = 0; i < d.x; ++i) {
            const double u = (i + 0.5 - d.x * 0.5) * g.pixSize.x;
            const double w = (j + 0.5 - d.y * 0.5) * g.pixSize.y;
            const std::array ray{ g.sdd * c + u * s, -g.sdd * s + u * c, w };
            const double length = std::hypot(ray[0], ray[1], ray[2]);
            for (int z = 0; z < v.z; ++z) {
                for (int y = 0; y < v.y; ++y) {
                    for (int x = 0; x < v.x; ++x) {
                        const std::array lower{ (x - v.x * 0.5) * spacing, (y - v.y * 0.5) * spacing,
                                                (z - v.z * 0.5) * spacing };
                        double begin = 0, end = 1;
                        for (int axis = 0; axis < 3; ++axis) {
                            const double lo = lower[axis] - source[axis];
                            const double hi = lo + spacing;
                            if (ray[axis] == 0) {
                                if (lo > 0 || hi <= 0) {
                                    end = 0;
                                }
                            } else {
                                const double a = lo / ray[axis], b = hi / ray[axis];
                                begin = std::max(begin, std::min(a, b));
                                end = std::min(end, std::max(a, b));
                            }
                        }
                        if (end > begin) {
                            visit(j * d.x + i, (z * v.y + y) * v.x + x, (end - begin) * length);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libcbct::testing_utils
