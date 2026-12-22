// SPDX-License-Identifier: LGPL-2.1-or-later
// Times the Metal NBNXM kernels on a water box (no reference check).
//   bench_nbnxm [numWaters=32000] [iterations=50]
#include "gmx_metal/nbnxm.h"
#include "water_box.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace gmx_metal;

int main(int argc, char** argv)
{
    if (!MetalNonbonded::available())
    {
        std::puts("SKIP: no Metal device");
        return 77;
    }
    const int     numWaters = argc > 1 ? std::atoi(argv[1]) : 32000;
    const int     iters     = argc > 2 ? std::atoi(argv[2]) : 50;
    ExclusionList excl;
    System        sys = test::makeWaterBox(numWaters, 11, &excl);

    NbnxmParams p;
    p.rcut       = 1.0F;
    p.rlist      = 1.1F;
    p.rlistInner = 1.0F;

    auto     t0   = std::chrono::steady_clock::now();
    Pairlist list = buildPairlist(sys, excl, p.rlist);
    auto     t1   = std::chrono::steady_clock::now();
    std::printf("%d atoms, rc %.2f nm, rlist %.2f nm: %d cluster pairs, CPU list build %.0f ms\n",
                sys.numAtoms(), p.rcut, p.rlist, list.numClusterPairs,
                std::chrono::duration<double, std::milli>(t1 - t0).count());

    MetalNbnxm gpu;
    struct Case
    {
        const char* name;
        CoulombType c;
        VdwType     v;
        bool        e;
    };
    for (const Case& k : { Case{ "Ewald, LJ cut, F", CoulombType::Ewald, VdwType::CutoffPotShift, false },
                           Case{ "Ewald, LJ cut, F+E", CoulombType::Ewald, VdwType::CutoffPotShift, true },
                           Case{ "Ewald, LJ-PME, F", CoulombType::Ewald, VdwType::LJPme, false },
                           Case{ "RF, LJ cut, F", CoulombType::ReactionField, VdwType::CutoffPotShift, false } })
    {
        p.coulomb         = k.c;
        p.vdw             = k.v;
        p.computeEnergies = k.e;
        gpu.setPairlist(list, sys, p);
        for (int i = 0; i < 20; ++i) { gpu.compute(); } // let GPU clocks ramp up
        std::vector<double> ms;
        for (int i = 0; i < iters; ++i)
        {
            ms.push_back(gpu.compute().gpuMs);
        }
        std::sort(ms.begin(), ms.end());
        const double med = ms[ms.size() / 2];
        std::printf("%-22s median %.3f ms\n", k.name, med);
    }
    std::printf("rolling prune (1/2 of list): %.3f ms\n", (gpu.prune(2), gpu.lastPruneMs()));
    return 0;
}
