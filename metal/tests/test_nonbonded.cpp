// SPDX-License-Identifier: LGPL-2.1-or-later
// Compares the Metal kernel with the double-precision CPU reference on a
// random LJ + charge system. Exit code 77 = skipped (no Metal device).
#include "gmx_metal/nonbonded.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace gmx_metal;

static System makeSystem(int n, unsigned seed)
{
    System sys;
    // ~100 atoms/nm^3, like water.
    const float L = std::cbrt(n / 100.0F);
    sys.box[0] = sys.box[1] = sys.box[2] = L;
    sys.numTypes = 2;
    // Rough SPC-like O and H parameters; combine geometrically.
    const float c6[2]  = { 2.617e-3F, 0.0F };
    const float c12[2] = { 2.634e-6F, 0.0F };
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
        {
            sys.c6.push_back(std::sqrt(c6[a] * c6[b]));
            sys.c12.push_back(std::sqrt(c12[a] * c12[b]));
        }
    }
    // Place atoms on a jittered lattice so no pair is unphysically close.
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> jitter(-0.03F, 0.03F);
    const int                             side = static_cast<int>(std::ceil(std::cbrt(double(n))));
    const float                           h    = L / side;
    for (int i = 0; i < n; ++i)
    {
        const int ix = i % side, iy = (i / side) % side, iz = i / (side * side);
        sys.x.push_back((ix + 0.5F) * h + jitter(rng));
        sys.x.push_back((iy + 0.5F) * h + jitter(rng));
        sys.x.push_back((iz + 0.5F) * h + jitter(rng));
        const bool oxygen = (i % 3 == 0);
        sys.type.push_back(oxygen ? 0 : 1);
        sys.q.push_back(oxygen ? -0.82F : 0.41F);
    }
    return sys;
}

int main(int argc, char** argv)
{
    if (!MetalNonbonded::available())
    {
        std::puts("SKIP: no Metal device");
        return 77;
    }
    const int n = argc > 1 ? std::atoi(argv[1]) : 3000;
    System    sys = makeSystem(n, 42);
    Params    p;
    p.rcut = 0.9F;

    MetalNonbonded gpu;
    std::printf("device: %s, atoms: %d, box: %.3f nm\n", gpu.deviceName().c_str(), n, sys.box[0]);

    auto   t0  = std::chrono::steady_clock::now();
    Result ref = computeReference(sys, p);
    auto   t1  = std::chrono::steady_clock::now();
    gpu.compute(sys, p); // warm-up
    Result got = gpu.compute(sys, p);

    double maxRel = 0, fNorm = 0;
    for (size_t k = 0; k < ref.f.size(); ++k)
    {
        fNorm = std::max(fNorm, std::fabs(double(ref.f[k])));
    }
    for (size_t k = 0; k < ref.f.size(); ++k)
    {
        maxRel = std::max(maxRel, std::fabs(double(got.f[k]) - ref.f[k]) / fNorm);
    }
    const double relLJ = std::fabs(got.eLJ - ref.eLJ) / std::max(1.0, std::fabs(ref.eLJ));
    const double relC  = std::fabs(got.eCoul - ref.eCoul) / std::max(1.0, std::fabs(ref.eCoul));

    std::printf("E_LJ   ref %14.6f  metal %14.6f  rel %.2e\n", ref.eLJ, got.eLJ, relLJ);
    std::printf("E_Coul ref %14.6f  metal %14.6f  rel %.2e\n", ref.eCoul, got.eCoul, relC);
    std::printf("max |dF| / max|F| = %.2e\n", maxRel);
    std::printf("CPU reference %.1f ms, Metal kernel %.3f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(), got.gpuMs);

    const bool ok = maxRel < 1e-4 && relLJ < 1e-4 && relC < 1e-4;
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
