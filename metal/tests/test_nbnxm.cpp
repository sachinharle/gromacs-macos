// SPDX-License-Identifier: LGPL-2.1-or-later
// Validates the Metal NBNXM kernels against the double-precision reference on a
// water box with exclusions, for every kernel flavour, and checks rolling pruning.
// Exit code 77 = skipped (no Metal device).
#include "gmx_metal/nbnxm.h"
#include "water_box.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace gmx_metal;

namespace
{
struct Errors
{
    double force, eLJ, eCoul, virial;
};

Errors compare(const NbnxmResult& ref, const NbnxmResult& got)
{
    double num = 0, den = 0;
    for (size_t k = 0; k < ref.f.size(); ++k)
    {
        const double d = double(got.f[k]) - ref.f[k];
        num += d * d;
        den += double(ref.f[k]) * ref.f[k];
    }
    double vmax = 0, vdiff = 0;
    for (int k = 0; k < 9; ++k)
    {
        vmax  = std::max(vmax, std::fabs(ref.virial[k]));
        vdiff = std::max(vdiff, std::fabs(got.virial[k] - ref.virial[k]));
    }
    return { std::sqrt(num / den),
             std::fabs(got.eLJ - ref.eLJ) / std::max(1.0, std::fabs(ref.eLJ)),
             std::fabs(got.eCoul - ref.eCoul) / std::max(1.0, std::fabs(ref.eCoul)),
             vdiff / vmax };
}

bool check(const char* name, const NbnxmResult& ref, const NbnxmResult& got, bool energies)
{
    const Errors e = compare(ref, got);
    const double tolF = 1e-5, tolE = 2e-5, tolV = 1e-4;
    bool ok = e.force < tolF && e.virial < tolV;
    if (energies)
    {
        ok = ok && e.eLJ < tolE && e.eCoul < tolE;
    }
    std::printf("%-28s rmsF %.1e  E_LJ %.1e  E_C %.1e  vir %.1e  %7.3f ms  %s\n", name, e.force,
                energies ? e.eLJ : 0.0, energies ? e.eCoul : 0.0, e.virial, got.gpuMs, ok ? "ok" : "FAIL");
    if (energies)
    {
        std::printf("%28s E_LJ %.6f / %.6f   E_C %.6f / %.6f\n", "", ref.eLJ, got.eLJ, ref.eCoul, got.eCoul);
    }
    return ok;
}
} // namespace

int main(int argc, char** argv)
{
    if (!MetalNonbonded::available())
    {
        std::puts("SKIP: no Metal device");
        return 77;
    }
    const int     numWaters = argc > 1 ? std::atoi(argv[1]) : 1500;
    ExclusionList excl;
    System        sys = test::makeWaterBox(numWaters, 7, &excl);

    NbnxmParams base;
    base.rcut       = 0.9F;
    base.rlist      = 1.0F;
    base.rlistInner = 0.92F;

    Pairlist list = buildPairlist(sys, excl, base.rlist);
    std::printf("%d atoms (%d padded), box %.3f nm, %zu i-entries, %zu j-groups, %d cluster pairs, %zu excl masks\n",
                sys.numAtoms(), list.numAtomsPadded, sys.box[0], list.sci.size(), list.cjPacked.size(),
                list.numClusterPairs, list.excl.size());

    MetalNbnxm gpu;
    bool       ok = true;

    struct Flavour
    {
        const char* name;
        CoulombType coul;
        VdwType     vdw;
    };
    const Flavour flavours[] = { { "RF + LJ cut", CoulombType::ReactionField, VdwType::CutoffPotShift },
                                 { "Ewald + LJ cut", CoulombType::Ewald, VdwType::CutoffPotShift },
                                 { "Ewald + LJ-PME", CoulombType::Ewald, VdwType::LJPme },
                                 { "RF + LJ-PME", CoulombType::ReactionField, VdwType::LJPme } };

    for (const auto& fl : flavours)
    {
        NbnxmParams p = base;
        p.coulomb     = fl.coul;
        p.vdw         = fl.vdw;
        const NbnxmResult ref = computeNbnxmReference(sys, excl, p);

        for (bool energies : { true, false })
        {
            p.computeEnergies = energies;
            gpu.setPairlist(list, sys, p);
            gpu.compute(); // warm-up and pipeline compile
            NbnxmResult got = gpu.compute();
            char        name[64];
            std::snprintf(name, sizeof(name), "%s%s", fl.name, energies ? " (F+E)" : " (F)");
            ok = check(name, ref, got, energies) && ok;
        }
    }

    // Rolling pruning: keep the list, move atoms a little, prune in 2 parts, compare.
    {
        NbnxmParams p = base;
        gpu.setPairlist(list, sys, p);
        gpu.prune(1);
        const int innerFresh = gpu.numInnerClusterPairs();

        std::mt19937                          rng(3);
        std::uniform_real_distribution<float> uni(-0.02F, 0.02F);
        System                                moved = sys;
        for (float& v : moved.x)
        {
            v += uni(rng);
        }
        gpu.setCoordinates(moved.x, moved.box);
        gpu.prune(2);
        gpu.prune(2);
        const NbnxmResult ref = computeNbnxmReference(moved, excl, p);
        NbnxmResult       got = gpu.compute();
        std::printf("rolling prune: %d -> %d inner cluster pairs (of %d), %.3f ms per part\n", innerFresh,
                    gpu.numInnerClusterPairs(), list.numClusterPairs, gpu.lastPruneMs());
        ok = check("Ewald + LJ cut, pruned", ref, got, true) && ok;
    }

    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
