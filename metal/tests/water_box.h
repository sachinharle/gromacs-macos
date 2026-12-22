// SPDX-License-Identifier: LGPL-2.1-or-later
// SPC/E-like water box with intramolecular exclusions, for tests and benchmarks.
#pragma once

#include "gmx_metal/nbnxm.h"

#include <cmath>
#include <random>

namespace gmx_metal::test
{

inline System makeWaterBox(int numWaters, unsigned seed, ExclusionList* excl)
{
    System sys;
    const float L = std::cbrt(numWaters / 33.4F); // ~1 g/cm^3
    sys.box[0] = sys.box[1] = sys.box[2] = L;
    sys.numTypes = 2; // O, H
    sys.c6  = { 0.0026173F, 0.0F, 0.0F, 0.0F };
    sys.c12 = { 2.6341e-6F, 0.0F, 0.0F, 0.0F };

    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
    const int   side = static_cast<int>(std::ceil(std::cbrt(double(numWaters))));
    const float h    = L / side;
    const float bond = 0.1F;
    const float half = 0.5F * 1.9106F; // half of 109.47 degrees

    excl->assign(3 * numWaters, {});
    for (int w = 0; w < numWaters; ++w)
    {
        const int ix = w % side, iy = (w / side) % side, iz = w / (side * side);
        float     o[3] = { (ix + 0.5F) * h + 0.05F * uni(rng), (iy + 0.5F) * h + 0.05F * uni(rng),
                       (iz + 0.5F) * h + 0.05F * uni(rng) };
        // random orthonormal pair (u, v) for the molecular plane
        float u[3] = { uni(rng), uni(rng), uni(rng) };
        float nu   = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        for (float& c : u) { c /= nu; }
        float t[3] = { uni(rng), uni(rng), uni(rng) };
        float v[3] = { u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0] };
        float nv   = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (float& c : v) { c /= nv; }

        const int a = 3 * w;
        for (int m = 0; m < 3; ++m) { sys.x.push_back(o[m]); }
        for (int s : { 1, -1 })
        {
            for (int m = 0; m < 3; ++m)
            {
                sys.x.push_back(o[m] + bond * (std::cos(half) * u[m] + s * std::sin(half) * v[m]));
            }
        }
        sys.q.insert(sys.q.end(), { -0.8476F, 0.4238F, 0.4238F });
        sys.type.insert(sys.type.end(), { 0, 1, 1 });
        (*excl)[a]     = { a + 1, a + 2 };
        (*excl)[a + 1] = { a, a + 2 };
        (*excl)[a + 2] = { a, a + 1 };
    }
    return sys;
}

} // namespace gmx_metal::test
