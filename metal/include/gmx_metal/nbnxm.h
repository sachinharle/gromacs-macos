// gmx_metal phase 1: NBNXM-style cluster-pair nonbonded interactions on Metal.
// SPDX-License-Identifier: LGPL-2.1-or-later
//
// The data layout mirrors the GROMACS GPU pair list (src/gromacs/nbnxm/pairlist.h,
// GPU layout with 8-atom clusters, 8-cluster super-clusters, j-groups of 4 and a
// cluster-pair split of 2) so that the kernels can later be driven by the pair
// lists GROMACS builds itself. Until then, buildPairlist() produces an
// equivalent list on the CPU.
#pragma once

#include "gmx_metal/nonbonded.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gmx_metal
{

constexpr int c_clusterSize            = 8;  //!< atoms per cluster (c_nbnxnGpuClusterSize)
constexpr int c_clustersPerSuper       = 8;  //!< clusters per super-cluster
constexpr int c_jGroupSize             = 4;  //!< j-clusters per packed group
constexpr int c_clusterPairSplit       = 2;  //!< SIMD-groups per 8x8 cluster pair
constexpr int c_exclWords              = c_clusterSize * c_clusterSize / c_clusterPairSplit; //!< 32
constexpr int c_numShifts              = 45; //!< GROMACS SHIFTS
constexpr int c_centralShift           = 22; //!< GROMACS c_centralShiftIndex

//! GROMACS XYZ2IS for shifts in [-2,2]x[-1,1]x[-1,1].
constexpr int shiftIndex(int x, int y, int z)
{
    return 5 * (3 * (z + 1) + (y + 1)) + (x + 2);
}

// Same field order and sizes as nbnxn_sci_t / nbnxn_im_ei_t / nbnxn_cj_packed_t / nbnxn_excl_t.
struct Sci
{
    int32_t sci;
    int32_t shift;
    int32_t cjPackedBegin;
    int32_t cjPackedEnd;
};
struct ImEi
{
    uint32_t imask;
    int32_t  exclInd;
};
struct CjPacked
{
    int32_t cj[c_jGroupSize];
    ImEi    imei[c_clusterPairSplit];
};
struct Excl
{
    uint32_t pair[c_exclWords];
};

enum class CoulombType
{
    ReactionField,
    Ewald, //!< real-space Ewald/PME, analytical correction
};

enum class VdwType
{
    CutoffPotShift, //!< plain LJ, potential-shift modifier
    LJPme,          //!< LJ-PME real space, geometric combination for the grid part
};

struct NbnxmParams
{
    CoulombType coulomb  = CoulombType::Ewald;
    VdwType     vdw      = VdwType::CutoffPotShift;
    float       rcut     = 1.0F;  //!< rcoulomb == rvdw (nm)
    float       rlist    = 1.1F;  //!< outer pair-list radius (nm)
    float       rlistInner = 1.0F; //!< inner radius for rolling pruning (nm)
    float       epsilonR  = 1.0F;
    float       epsilonRF = 0.0F; //!< 0 = infinity
    float       ewaldRTol   = 1e-5F; //!< sets the Coulomb Ewald coefficient like GROMACS' ewald-rtol
    float       ewaldRTolLJ = 1e-3F; //!< sets the LJ-PME coefficient like GROMACS' ewald-rtol-lj
    bool        computeEnergies = true;
    bool        computeShiftForces = true;
};

//! Derived constants, as in GROMACS' interaction_const_t.
struct NbnxmConstants
{
    double epsfac, krf, crf;
    double ewaldCoeffQ, shEwald;
    double ewaldCoeffLJ, shLJEwald;
    double repulsionShift, dispersionShift; //!< cpot values (-1/rc^12, -1/rc^6)
};
NbnxmConstants nbnxmConstants(const NbnxmParams& p);

//! Topological exclusions: excl[i] lists atoms j (j != i) excluded from i. Must be symmetric.
using ExclusionList = std::vector<std::vector<int32_t>>;

//! A GPU-layout pair list plus the atom data in cluster order.
struct Pairlist
{
    int                       numAtomsReal = 0;
    int                       numAtomsPadded = 0; //!< multiple of 64
    std::vector<int32_t>      atomIndex; //!< padded slot -> original atom, -1 for filler
    std::vector<float>        xq;        //!< 4 per padded slot, in the box
    std::vector<int32_t>      type;      //!< per padded slot; filler uses the extra type numTypes
    std::vector<Sci>          sci;
    std::vector<CjPacked>     cjPacked;
    std::vector<Excl>         excl;      //!< excl[0] = all interacting
    std::array<float, 3 * c_numShifts> shiftVec{};
    int                       numClusterPairs = 0; //!< i-j cluster pairs in the list
    std::vector<float>        imageOffset; //!< per original atom: image shift applied at build time

    //! Copy new coordinates (original order) into xq without rebuilding the list.
    void updateCoordinates(const std::vector<float>& x, const float box[3]);
};

//! Build a list with all cluster pairs whose bounding boxes are within rlist. Requires
//! a rectangular box with every edge longer than 2*rlist.
Pairlist buildPairlist(const System& sys, const ExclusionList& excl, float rlist);

struct NbnxmResult
{
    std::vector<float>   f;     //!< forces, 3 per atom, original order
    double               eLJ   = 0;
    double               eCoul = 0;
    std::array<double, 9> virial{}; //!< -0.5 sum r (x) f, row-major
    double               gpuMs = 0;
};

//! Double-precision O(N^2) reference with the same physics: exclusion corrections,
//! self terms, potential shifts, LJ-PME grid correction.
NbnxmResult computeNbnxmReference(const System& sys, const ExclusionList& excl, const NbnxmParams& p);

class MetalNbnxm
{
public:
    MetalNbnxm();
    ~MetalNbnxm();
    MetalNbnxm(const MetalNbnxm&)            = delete;
    MetalNbnxm& operator=(const MetalNbnxm&) = delete;

    //! Upload a freshly built list and the per-type parameters.
    void setPairlist(const Pairlist& list, const System& sys, const NbnxmParams& p);
    //! Update coordinates (list must be current), original order.
    void setCoordinates(const std::vector<float>& x, const float box[3]);

    //! Rolling prune, as GROMACS' prune-only kernel. The first call after setPairlist
    //! prunes the whole list to rlist (kept) and rlistInner (used by compute());
    //! later calls redo the inner prune for 1/numParts of the list each.
    void prune(int numParts = 1);

    //! Evaluate forces (and energies/virial if enabled in the params).
    NbnxmResult compute();

    //! Number of cluster pairs left in the inner (pruned) list.
    int numInnerClusterPairs() const;
    double lastPruneMs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gmx_metal
