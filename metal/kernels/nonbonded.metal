// SPDX-License-Identifier: LGPL-2.1-or-later
// Short-range nonbonded kernel: LJ (C6/C12) + reaction-field Coulomb.
// One thread per i-atom, j-atoms streamed through threadgroup memory in tiles.
// Forces are accumulated per i (no Newton's third law), so there are no atomics;
// energies are halved to count each pair once.
#include <metal_stdlib>
using namespace metal;

struct NbParams
{
    float3 box;
    float  rcut2;
    float  epsfac;  // ONE_4PI_EPS0 / epsilon_r
    float  krf;
    float  crf;
    uint   numAtoms;
    uint   numTypes;
};

constant constexpr uint kTile = 256;

kernel void nonbonded_rf(device const float4*   xq      [[buffer(0)]], // x,y,z,q
                         device const int*      type    [[buffer(1)]],
                         device const float2*   c6c12   [[buffer(2)]],
                         constant NbParams&     p       [[buffer(3)]],
                         device float4*         fOut    [[buffer(4)]], // fx,fy,fz,_
                         device float2*         eOut    [[buffer(5)]], // eLJ,eCoul per i
                         uint                   gid     [[thread_position_in_grid]],
                         uint                   lid     [[thread_position_in_threadgroup]],
                         uint                   tgSize  [[threads_per_threadgroup]])
{
    threadgroup float4 tileXq[kTile];
    threadgroup int    tileType[kTile];

    const bool   active = gid < p.numAtoms;
    const float4 xqi    = active ? xq[gid] : float4(0);
    const int    ti     = active ? type[gid] : 0;
    const float3 invBox = 1.0f / p.box;

    float3 fi   = 0;
    float  eLJ  = 0;
    float  eC   = 0;

    for (uint base = 0; base < p.numAtoms; base += tgSize)
    {
        uint j = base + lid;
        tileXq[lid]   = j < p.numAtoms ? xq[j] : float4(0);
        tileType[lid] = j < p.numAtoms ? type[j] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint count = min(tgSize, p.numAtoms - base);
        for (uint k = 0; active && k < count; ++k)
        {
            if (base + k == gid) { continue; }
            float4 xqj = tileXq[k];
            float3 d   = xqi.xyz - xqj.xyz;
            d -= p.box * rint(d * invBox);      // minimum image
            float r2 = dot(d, d);
            if (r2 >= p.rcut2) { continue; }

            float rinv  = rsqrt(r2);
            float rinv2 = rinv * rinv;
            float rinv6 = rinv2 * rinv2 * rinv2;
            float2 cc   = c6c12[ti * p.numTypes + tileType[k]];

            float vlj   = cc.y * rinv6 * rinv6 - cc.x * rinv6;
            float flj   = (12.0f * cc.y * rinv6 * rinv6 - 6.0f * cc.x * rinv6) * rinv2;

            float qq    = p.epsfac * xqi.w * xqj.w;
            float vc    = qq * (rinv + p.krf * r2 - p.crf);
            float fc    = qq * (rinv * rinv2 - 2.0f * p.krf);

            fi  += (flj + fc) * d;
            eLJ += vlj;
            eC  += vc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active)
    {
        fOut[gid] = float4(fi, 0);
        eOut[gid] = float2(0.5f * eLJ, 0.5f * eC);
    }
}
