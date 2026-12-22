// SPDX-License-Identifier: LGPL-2.1-or-later
#include "gmx_metal/nonbonded.h"
#include "rf_constants.h"

#include <cmath>

namespace gmx_metal
{

Result computeReference(const System& sys, const Params& p)
{
    const int    n      = sys.numAtoms();
    const auto   rf     = reactionFieldConstants(p);
    const double rcut2  = double(p.rcut) * p.rcut;
    const double epsfac = c_one4PiEps0 / p.epsilonR;

    Result res;
    res.f.assign(3 * n, 0.0F);
    std::vector<double> f(3 * n, 0.0);

    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double d[3];
            double r2 = 0;
            for (int m = 0; m < 3; ++m)
            {
                d[m] = double(sys.x[3 * i + m]) - sys.x[3 * j + m];
                d[m] -= sys.box[m] * std::nearbyint(d[m] / sys.box[m]);
                r2 += d[m] * d[m];
            }
            if (r2 >= rcut2)
            {
                continue;
            }
            const double rinv2 = 1.0 / r2;
            const double rinv  = std::sqrt(rinv2);
            const double rinv6 = rinv2 * rinv2 * rinv2;
            const int    t     = sys.type[i] * sys.numTypes + sys.type[j];
            const double c6 = sys.c6[t], c12 = sys.c12[t];

            const double qq   = epsfac * sys.q[i] * sys.q[j];
            const double fscal = (12 * c12 * rinv6 * rinv6 - 6 * c6 * rinv6) * rinv2
                                 + qq * (rinv * rinv2 - 2 * rf.krf);
            res.eLJ += c12 * rinv6 * rinv6 - c6 * rinv6;
            res.eCoul += qq * (rinv + rf.krf * r2 - rf.crf);
            for (int m = 0; m < 3; ++m)
            {
                f[3 * i + m] += fscal * d[m];
                f[3 * j + m] -= fscal * d[m];
            }
        }
    }
    for (int k = 0; k < 3 * n; ++k)
    {
        res.f[k] = static_cast<float>(f[k]);
    }
    return res;
}

} // namespace gmx_metal
