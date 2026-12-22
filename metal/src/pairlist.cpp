// SPDX-License-Identifier: LGPL-2.1-or-later
// CPU construction of a GROMACS-GPU-layout cluster pair list.
#include "gmx_metal/nbnxm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

namespace gmx_metal
{
namespace
{

constexpr int c_superSize = c_clusterSize * c_clustersPerSuper; // 64 atoms

struct BBox
{
    float lo[3] = { 1e30F, 1e30F, 1e30F };
    float hi[3] = { -1e30F, -1e30F, -1e30F };
    bool  empty() const { return lo[0] > hi[0]; }
    void  add(const float* x)
    {
        for (int m = 0; m < 3; ++m)
        {
            lo[m] = std::min(lo[m], x[m]);
            hi[m] = std::max(hi[m], x[m]);
        }
    }
    void add(const BBox& b)
    {
        for (int m = 0; m < 3; ++m)
        {
            lo[m] = std::min(lo[m], b.lo[m]);
            hi[m] = std::max(hi[m], b.hi[m]);
        }
    }
};

//! Squared distance between box a shifted by s and box b.
float bbDist2(const BBox& a, const float* s, const BBox& b)
{
    float d2 = 0;
    for (int m = 0; m < 3; ++m)
    {
        const float d = std::max({ 0.0F, a.lo[m] + s[m] - b.hi[m], b.lo[m] - (a.hi[m] + s[m]) });
        d2 += d * d;
    }
    return d2;
}

//! Recursively split atoms (sorted spatially) into 2x2x2 clusters of up to 8 atoms.
void splitIntoClusters(std::vector<int>& atoms, size_t begin, size_t end, int capacity, int depth,
                       const std::vector<float>& x, std::vector<int>& slots, int slotBase)
{
    if (capacity == c_clusterSize)
    {
        for (size_t k = begin; k < end; ++k)
        {
            slots[slotBase + (k - begin)] = atoms[k];
        }
        return;
    }
    const int axis = 2 - depth; // z, then y, then x
    std::sort(atoms.begin() + begin, atoms.begin() + end,
              [&](int a, int b) { return x[3 * a + axis] < x[3 * b + axis]; });
    const size_t n     = end - begin;
    const size_t first = std::min(n, size_t(capacity / 2));
    splitIntoClusters(atoms, begin, begin + first, capacity / 2, depth + 1, x, slots, slotBase);
    splitIntoClusters(atoms, begin + first, end, capacity / 2, depth + 1, x, slots, slotBase + capacity / 2);
}

} // namespace

Pairlist buildPairlist(const System& sys, const ExclusionList& exclusions, float rlist)
{
    const int n = sys.numAtoms();
    for (int m = 0; m < 3; ++m)
    {
        if (sys.box[m] <= 2 * rlist)
        {
            throw std::invalid_argument("box edges must be longer than 2*rlist");
        }
    }
    if (!exclusions.empty() && static_cast<int>(exclusions.size()) != n)
    {
        throw std::invalid_argument("exclusion list size must equal the number of atoms");
    }

    // Put atoms in the box.
    std::vector<float> x(3 * n);
    for (int i = 0; i < n; ++i)
    {
        for (int m = 0; m < 3; ++m)
        {
            float v = sys.x[3 * i + m];
            v -= sys.box[m] * std::floor(v / sys.box[m]);
            x[3 * i + m] = (v >= sys.box[m]) ? 0.0F : v;
        }
    }

    // xy columns about one super-cluster wide; atoms in a column sorted along z.
    const double density = n / (double(sys.box[0]) * sys.box[1] * sys.box[2]);
    const double side    = std::cbrt(c_superSize / density);
    const int    ncx     = std::max(1, int(std::lround(sys.box[0] / side)));
    const int    ncy     = std::max(1, int(std::lround(sys.box[1] / side)));
    std::vector<std::vector<int>> columns(ncx * ncy);
    for (int i = 0; i < n; ++i)
    {
        const int cx = std::min(ncx - 1, int(x[3 * i] / sys.box[0] * ncx));
        const int cy = std::min(ncy - 1, int(x[3 * i + 1] / sys.box[1] * ncy));
        columns[cy * ncx + cx].push_back(i);
    }

    Pairlist list;
    list.numAtomsReal = n;
    std::vector<int>& slots = list.atomIndex;
    for (auto& col : columns)
    {
        std::sort(col.begin(), col.end(), [&](int a, int b) { return x[3 * a + 2] < x[3 * b + 2]; });
        for (size_t s = 0; s < col.size(); s += c_superSize)
        {
            const size_t e    = std::min(col.size(), s + c_superSize);
            const int    base = static_cast<int>(slots.size());
            slots.resize(base + c_superSize, -1);
            splitIntoClusters(col, s, e, c_superSize, 0, x, slots, base);
        }
    }
    const int numSlots    = static_cast<int>(slots.size());
    const int numClusters = numSlots / c_clusterSize;
    const int numSuper    = numClusters / c_clustersPerSuper;
    list.numAtomsPadded   = numSlots;

    // Atom data in slot order; fillers sit on the first atom of their cluster
    // (or the super-cluster), carry no charge and the zero-parameter type.
    list.xq.assign(4 * numSlots, 0.0F);
    list.type.assign(numSlots, sys.numTypes);
    std::vector<BBox> cbb(numClusters), sbb(numSuper);
    for (int c = 0; c < numClusters; ++c)
    {
        for (int k = 0; k < c_clusterSize; ++k)
        {
            const int a = slots[c * c_clusterSize + k];
            if (a >= 0)
            {
                cbb[c].add(&x[3 * a]);
            }
        }
        if (!cbb[c].empty())
        {
            sbb[c / c_clustersPerSuper].add(cbb[c]);
        }
    }
    for (int sidx = 0; sidx < numSlots; ++sidx)
    {
        int a = slots[sidx];
        if (a >= 0)
        {
            std::memcpy(&list.xq[4 * sidx], &x[3 * a], 3 * sizeof(float));
            list.xq[4 * sidx + 3] = sys.q[a];
            list.type[sidx]       = sys.type[a];
        }
        else
        {
            const int sc = sidx / c_superSize;
            for (int m = 0; m < 3; ++m)
            {
                list.xq[4 * sidx + m] = sbb[sc].empty() ? 0.0F : sbb[sc].lo[m];
            }
        }
    }

    // Shift vectors in GROMACS order.
    for (int z = -1; z <= 1; ++z)
    {
        for (int y = -1; y <= 1; ++y)
        {
            for (int xs = -2; xs <= 2; ++xs)
            {
                const int is              = shiftIndex(xs, y, z);
                list.shiftVec[3 * is]     = xs * sys.box[0];
                list.shiftVec[3 * is + 1] = y * sys.box[1];
                list.shiftVec[3 * is + 2] = z * sys.box[2];
            }
        }
    }

    auto excluded = [&](int a, int b) {
        if (exclusions.empty())
        {
            return false;
        }
        const auto& e = exclusions[a];
        return std::find(e.begin(), e.end(), b) != e.end();
    };

    // excl[0]: everything interacts.
    Excl all;
    std::fill(std::begin(all.pair), std::end(all.pair), ~0U);
    list.excl.push_back(all);
    std::map<std::vector<uint32_t>, int> exclIndex;

    const float rl2 = rlist * rlist;
    struct JEntry
    {
        int      cj;
        uint32_t imask; // 8 bits, one per i-cluster
    };
    std::vector<JEntry> jlist;

    for (int sci = 0; sci < numSuper; ++sci)
    {
        if (sbb[sci].empty())
        {
            continue;
        }
        for (int tz = -1; tz <= 1; ++tz)
        {
            for (int ty = -1; ty <= 1; ++ty)
            {
                for (int tx = -1; tx <= 1; ++tx)
                {
                    const int   is    = shiftIndex(tx, ty, tz);
                    const float s[3]  = { tx * sys.box[0], ty * sys.box[1], tz * sys.box[2] };
                    const bool  central = (is == c_centralShift);
                    jlist.clear();
                    for (int scj = sci; scj < numSuper; ++scj)
                    {
                        if (sbb[scj].empty() || bbDist2(sbb[sci], s, sbb[scj]) >= rl2)
                        {
                            continue;
                        }
                        for (int cj = scj * c_clustersPerSuper; cj < (scj + 1) * c_clustersPerSuper; ++cj)
                        {
                            if (cbb[cj].empty())
                            {
                                continue;
                            }
                            uint32_t m = 0;
                            for (int i = 0; i < c_clustersPerSuper; ++i)
                            {
                                const int ci = sci * c_clustersPerSuper + i;
                                if (cbb[ci].empty())
                                {
                                    continue;
                                }
                                // Each cluster pair once: ci < cj, or ci == cj with the
                                // central or a "positive" shift.
                                const bool canonical = ci < cj || (ci == cj && is >= c_centralShift);
                                if (canonical && bbDist2(cbb[ci], s, cbb[cj]) < rl2)
                                {
                                    m |= 1U << i;
                                }
                            }
                            if (m)
                            {
                                jlist.push_back({ cj, m });
                            }
                        }
                    }
                    if (jlist.empty())
                    {
                        continue;
                    }

                    Sci entry{ sci, is, static_cast<int>(list.cjPacked.size()), 0 };
                    for (size_t g = 0; g < jlist.size(); g += c_jGroupSize)
                    {
                        CjPacked pack{};
                        uint32_t imask = 0;
                        for (int jm = 0; jm < c_jGroupSize; ++jm)
                        {
                            const size_t k = g + jm;
                            pack.cj[jm]    = k < jlist.size() ? jlist[k].cj : 0;
                            if (k < jlist.size())
                            {
                                imask |= jlist[k].imask << (jm * c_clustersPerSuper);
                                list.numClusterPairs += __builtin_popcount(jlist[k].imask);
                            }
                        }
                        for (int w = 0; w < c_clusterPairSplit; ++w)
                        {
                            std::vector<uint32_t> words(c_exclWords, ~0U);
                            bool                  allOnes = true;
                            for (int t = 0; t < c_exclWords; ++t)
                            {
                                const int tidxi = t % c_clusterSize;
                                const int tidxj = t / c_clusterSize + w * (c_clusterSize / c_clusterPairSplit);
                                for (int jm = 0; jm < c_jGroupSize; ++jm)
                                {
                                    for (int i = 0; i < c_clustersPerSuper; ++i)
                                    {
                                        const int bit = jm * c_clustersPerSuper + i;
                                        if (!(imask & (1U << bit)))
                                        {
                                            continue;
                                        }
                                        const int ci = sci * c_clustersPerSuper + i;
                                        const int cj = pack.cj[jm];
                                        const int ai = slots[ci * c_clusterSize + tidxi];
                                        const int aj = slots[cj * c_clusterSize + tidxj];
                                        const bool interacts =
                                                ai >= 0 && aj >= 0
                                                && !(central && ci == cj && tidxj <= tidxi)
                                                && !(ai != aj && excluded(ai, aj));
                                        if (!interacts)
                                        {
                                            words[t] &= ~(1U << bit);
                                            allOnes = false;
                                        }
                                    }
                                }
                            }
                            pack.imei[w].imask = imask;
                            if (allOnes)
                            {
                                pack.imei[w].exclInd = 0;
                            }
                            else
                            {
                                auto it = exclIndex.find(words);
                                if (it == exclIndex.end())
                                {
                                    Excl ex;
                                    std::copy(words.begin(), words.end(), ex.pair);
                                    it = exclIndex.emplace(words, static_cast<int>(list.excl.size())).first;
                                    list.excl.push_back(ex);
                                }
                                pack.imei[w].exclInd = it->second;
                            }
                        }
                        list.cjPacked.push_back(pack);
                    }
                    entry.cjPackedEnd = static_cast<int>(list.cjPacked.size());
                    list.sci.push_back(entry);
                }
            }
        }
    }

    // Remember which periodic image each atom was put in, for coordinate updates.
    list.imageOffset.assign(3 * n, 0.0F);
    for (int i = 0; i < 3 * n; ++i)
    {
        list.imageOffset[i] = x[i] - sys.x[i];
    }
    return list;
}

void Pairlist::updateCoordinates(const std::vector<float>& xNew, const float /*box*/[3])
{
    for (int s = 0; s < numAtomsPadded; ++s)
    {
        const int a = atomIndex[s];
        if (a >= 0)
        {
            for (int m = 0; m < 3; ++m)
            {
                xq[4 * s + m] = xNew[3 * a + m] + imageOffset[3 * a + m];
            }
        }
    }
}

} // namespace gmx_metal
