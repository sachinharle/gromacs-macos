// gmx_metal: Metal (Apple GPU) compute backend prototype for GROMACS.
// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Phase 0: a self-contained short-range nonbonded kernel (Lennard-Jones +
// reaction-field Coulomb, plain cutoff, rectangular PBC) with the same
// physical conventions as GROMACS, plus a CPU reference to validate it.
// See docs/metal-backend.md for how this grows into an NBNXM backend.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gmx_metal
{

//! Coulomb prefactor 1/(4 pi eps0) in GROMACS units (kJ mol^-1 nm e^-2).
constexpr double c_one4PiEps0 = 138.935458;

struct System
{
    std::vector<float>   x;      //!< positions, 3 per atom (nm)
    std::vector<float>   q;      //!< charges (e)
    std::vector<int32_t> type;   //!< LJ atom type per atom
    int                  numTypes = 0;
    std::vector<float>   c6;     //!< numTypes*numTypes, kJ mol^-1 nm^6
    std::vector<float>   c12;    //!< numTypes*numTypes, kJ mol^-1 nm^12
    float                box[3] = { 0, 0, 0 }; //!< rectangular box (nm)

    int numAtoms() const { return static_cast<int>(q.size()); }
};

struct Params
{
    float rcut      = 1.0F;  //!< cutoff (nm)
    float epsilonR  = 1.0F;  //!< relative dielectric
    float epsilonRF = 0.0F;  //!< reaction-field dielectric; 0 means infinity
};

struct Result
{
    std::vector<float> f;     //!< forces, 3 per atom (kJ mol^-1 nm^-1)
    double             eLJ   = 0;
    double             eCoul = 0;
    double             gpuMs = 0; //!< kernel time from command-buffer timestamps (GPU path only)
};

//! Reference O(N^2) implementation in double precision on the CPU.
Result computeReference(const System& sys, const Params& p);

//! Metal implementation. Construction compiles the kernel at runtime, so no
//! offline Metal toolchain is needed.
class MetalNonbonded
{
public:
    //! True when a Metal device is present.
    static bool available();

    MetalNonbonded();
    ~MetalNonbonded();
    MetalNonbonded(const MetalNonbonded&)            = delete;
    MetalNonbonded& operator=(const MetalNonbonded&) = delete;

    std::string deviceName() const;
    Result      compute(const System& sys, const Params& p);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gmx_metal
