// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include "gmx_metal/nonbonded.h"

namespace gmx_metal
{

struct RFConstants
{
    double krf;
    double crf;
};

//! Same definitions as GROMACS' interaction_const_t (reaction-field, eps_rf=0 => infinity).
inline RFConstants reactionFieldConstants(const Params& p)
{
    const double rc3 = double(p.rcut) * p.rcut * p.rcut;
    double       krf = (p.epsilonRF == 0.0F)
                         ? 1.0 / (2.0 * rc3)
                         : (p.epsilonRF - p.epsilonR) / ((2.0 * p.epsilonRF + p.epsilonR) * rc3);
    return { krf, 1.0 / p.rcut + krf * p.rcut * p.rcut };
}

} // namespace gmx_metal
