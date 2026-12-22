// SPDX-License-Identifier: LGPL-2.1-or-later
// Double-precision reference for the NBNXM-style kernels. Independent of the
// pair list: loops over all atom pairs with the minimum-image convention.
#include "gmx_metal/nbnxm.h"
#include "rf_constants.h"

#include <algorithm>
#include <cmath>

namespace gmx_metal
{
namespace
{
constexpr double c_pi = 3.14159265358979323846;

//! GROMACS calc_ewaldcoeff_q: beta with erfc(beta*rc) = rtol.
double ewaldCoeffQ(double rc, double rtol)
{
    double lo = 0, hi = 5;
    while (std::erfc(hi * rc) > rtol)
    {
        hi *= 2;
    }
    for (int k = 0; k < 100; ++k)
    {
        const double mid = 0.5 * (lo + hi);
        (std::erfc(mid * rc) > rtol ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

//! g(x) = exp(-x^2) (1 + x^2 + x^4/2), the LJ-PME real-space screening.
double ljPmeG(double x2)
{
    return std::exp(-x2) * (1 + x2 + 0.5 * x2 * x2);
}

//! GROMACS calc_ewaldcoeff_lj: beta with g(beta*rc) = rtol.
double ewaldCoeffLJ(double rc, double rtol)
{
    double lo = 0, hi = 5;
    while (ljPmeG(hi * hi * rc * rc) > rtol)
    {
        hi *= 2;
    }
    for (int k = 0; k < 100; ++k)
    {
        const double mid = 0.5 * (lo + hi);
        (ljPmeG(mid * mid * rc * rc) > rtol ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}
} // namespace

NbnxmConstants nbnxmConstants(const NbnxmParams& p)
{
    NbnxmConstants c{};
    const double   rc = p.rcut;
    c.epsfac          = c_one4PiEps0 / p.epsilonR;
    if (p.coulomb == CoulombType::ReactionField)
    {
        Params rf;
        rf.rcut      = p.rcut;
        rf.epsilonR  = p.epsilonR;
        rf.epsilonRF = p.epsilonRF;
        const auto k = reactionFieldConstants(rf);
        c.krf        = k.krf;
        c.crf        = k.crf;
    }
    else
    {
        c.ewaldCoeffQ = ewaldCoeffQ(rc, p.ewaldRTol);
        c.shEwald     = std::erfc(c.ewaldCoeffQ * rc) / rc;
    }
    if (p.vdw == VdwType::LJPme)
    {
        c.ewaldCoeffLJ = ewaldCoeffLJ(rc, p.ewaldRTolLJ);
        const double b2rc2 = c.ewaldCoeffLJ * c.ewaldCoeffLJ * rc * rc;
        c.shLJEwald        = (ljPmeG(b2rc2) - 1) / std::pow(rc, 6);
    }
    c.repulsionShift  = -1.0 / std::pow(rc, 12);
    c.dispersionShift = -1.0 / std::pow(rc, 6);
    return c;
}

NbnxmResult computeNbnxmReference(const System& sys, const ExclusionList& excl, const NbnxmParams& p)
{
    const int    n   = sys.numAtoms();
    const auto   c   = nbnxmConstants(p);
    const double rc2 = double(p.rcut) * p.rcut;
    const double bq  = c.ewaldCoeffQ;
    const double bl2 = c.ewaldCoeffLJ * c.ewaldCoeffLJ;
    const double bl6 = bl2 * bl2 * bl2;
    const bool   ewald = p.coulomb == CoulombType::Ewald;
    const bool   ljpme = p.vdw == VdwType::LJPme;

    auto c6grid = [&](int ti, int tj) {
        return std::sqrt(double(sys.c6[ti * sys.numTypes + ti]) * sys.c6[tj * sys.numTypes + tj]);
    };

    NbnxmResult res;
    std::vector<double> f(3 * n, 0.0);
    std::array<double, 9> vir{};

    // Self terms (what the GPU kernels add on the diagonal super-cluster).
    for (int i = 0; i < n; ++i)
    {
        const double q2 = c.epsfac * sys.q[i] * sys.q[i];
        res.eCoul += ewald ? -bq / std::sqrt(c_pi) * q2 : -0.5 * c.crf * q2;
        if (ljpme)
        {
            res.eLJ += sys.c6[sys.type[i] * (sys.numTypes + 1)] * bl6 / 12.0;
        }
    }

    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double d[3], r2 = 0;
            for (int m = 0; m < 3; ++m)
            {
                d[m] = double(sys.x[3 * i + m]) - sys.x[3 * j + m];
                d[m] -= sys.box[m] * std::nearbyint(d[m] / sys.box[m]);
                r2 += d[m] * d[m];
            }
            if (r2 >= rc2)
            {
                continue;
            }
            const bool isExcl = !excl.empty()
                                && std::find(excl[i].begin(), excl[i].end(), j) != excl[i].end();
            const double r    = std::sqrt(r2);
            const double rinv = 1 / r, rinv2 = rinv * rinv, rinv6 = rinv2 * rinv2 * rinv2;
            const int    t    = sys.type[i] * sys.numTypes + sys.type[j];
            const double C6 = sys.c6[t], C12 = sys.c12[t];
            const double qq = c.epsfac * sys.q[i] * sys.q[j];

            double fscal = 0; // F/r
            if (!isExcl)
            {
                res.eLJ += C12 * (rinv6 * rinv6 + c.repulsionShift) - C6 * (rinv6 + c.dispersionShift);
                fscal += (12 * C12 * rinv6 * rinv6 - 6 * C6 * rinv6) * rinv2;
            }
            if (ljpme)
            {
                const double cg  = c6grid(sys.type[i], sys.type[j]);
                const double x2  = bl2 * r2;
                const double ex  = std::exp(-x2);
                const double pol = 1 + x2 + 0.5 * x2 * x2;
                res.eLJ += cg * (rinv6 * (1 - ex * pol) + (isExcl ? 0.0 : c.shLJEwald));
                fscal += 6 * cg * (rinv6 - ex * (rinv6 * pol + bl6 / 6)) * rinv2;
            }
            if (ewald)
            {
                const double erfv = std::erf(bq * r);
                const double gaus = 2 * bq / std::sqrt(c_pi) * std::exp(-bq * bq * r2);
                if (isExcl)
                {
                    res.eCoul += -qq * erfv * rinv;
                    fscal += qq * (gaus * rinv2 - erfv * rinv * rinv2);
                }
                else
                {
                    res.eCoul += qq * ((1 - erfv) * rinv - c.shEwald);
                    fscal += qq * ((1 - erfv) * rinv * rinv2 + gaus * rinv2);
                }
            }
            else
            {
                res.eCoul += qq * ((isExcl ? 0 : rinv) + c.krf * r2 - c.crf);
                fscal += qq * ((isExcl ? 0 : rinv * rinv2) - 2 * c.krf);
            }
            for (int m = 0; m < 3; ++m)
            {
                f[3 * i + m] += fscal * d[m];
                f[3 * j + m] -= fscal * d[m];
                for (int k = 0; k < 3; ++k)
                {
                    vir[3 * m + k] -= 0.5 * d[m] * fscal * d[k];
                }
            }
        }
    }
    res.f.assign(f.begin(), f.end());
    res.virial = vir;
    return res;
}

} // namespace gmx_metal
