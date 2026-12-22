// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Metal port of the GROMACS NBNXM GPU cluster-pair kernels
// (src/gromacs/nbnxm/opencl/nbnxm_ocl_kernel.clh and nbnxm_ocl_kernel_pruneonly.clh).
//
// Layout: one threadgroup of 8x8 = 64 threads per i-super-cluster entry, made of
// two 32-wide SIMD-groups, each handling one half (4 atoms) of every j-cluster,
// exactly like the two "warps" of the CUDA/OpenCL kernels. Kernel flavours are
// selected with function constants instead of preprocessor macros.
#include <metal_stdlib>
using namespace metal;

constant int  kElec         [[function_constant(0)]]; // 0 = reaction-field, 1 = Ewald (analytical)
constant bool kLjPme        [[function_constant(1)]]; // LJ-PME grid correction, geometric rule
constant bool kCalcEnergies [[function_constant(2)]];
constant bool kFreshList    [[function_constant(3)]]; // prune kernel: first prune after search

constant constexpr int c_clSize         = 8;
constant constexpr int c_numClPerSupercl = 8;
constant constexpr int c_jGroupSize     = 4;
constant constexpr int c_centralShift   = 22;
constant constexpr float c_minDist2     = 3.82e-07f; // c_nbnxnMinDistanceSquared
constant constexpr uint c_superClMask   = (1u << c_numClPerSupercl) - 1u;
constant constexpr float c_oneSixth     = 0.16666667f;
constant constexpr float c_oneTwelfth   = 0.08333333f;
constant constexpr float c_1SqrtPi      = 0.564189583547756f;

struct Sci      { int sci; int shift; int cjPackedBegin; int cjPackedEnd; };
struct ImEi     { uint imask; int exclInd; };
struct CjPacked { int cj[4]; ImEi imei[2]; };
struct Excl     { uint pair[32]; };

struct NbParams
{
    int   numTypes;       // including the filler type
    float epsfac;
    float rcoulombSq;
    float twoKrf;
    float cRf;
    float ewaldBeta;
    float shEwald;
    float ewaldCoeffLJ;
    float shLJEwald;
    float repulsionCpot;
    float dispersionCpot;
    float rlistOuterSq;
    float rlistInnerSq;
    int   calcFshift;
};

// Analytical Ewald force correction, from GROMACS pmecorrF().
static inline float pmecorrF(float z2)
{
    const float FN6 = -1.7357322914161492954e-8f;
    const float FN5 = 1.4703624142580877519e-6f;
    const float FN4 = -0.000053401640219807709149f;
    const float FN3 = 0.0010054721316683106153f;
    const float FN2 = -0.019278317264888380590f;
    const float FN1 = 0.069670166153766424023f;
    const float FN0 = -0.75225204789749321333f;
    const float FD4 = 0.0011193462567257629232f;
    const float FD3 = 0.014866955030185295499f;
    const float FD2 = 0.11583842382862377919f;
    const float FD1 = 0.50736591960530292870f;
    const float FD0 = 1.0f;

    const float z4 = z2 * z2;
    float polyFD0 = FD4 * z4 + FD2;
    float polyFD1 = FD3 * z4 + FD1;
    polyFD0       = polyFD0 * z4 + FD0;
    polyFD0       = polyFD1 * z2 + polyFD0;
    polyFD0       = 1.0f / polyFD0;

    float polyFN0 = FN6 * z4 + FN4;
    float polyFN1 = FN5 * z4 + FN3;
    polyFN0       = polyFN0 * z4 + FN2;
    polyFN1       = polyFN1 * z4 + FN1;
    polyFN0       = polyFN0 * z4 + FN0;
    polyFN0       = polyFN1 * z2 + polyFN0;
    return polyFN0 * polyFD0;
}

// erfc for x >= 0 with fractional error < 1.2e-7 (Chebyshev fit); MSL has no erf/erfc.
static inline float erfcPos(float x)
{
    const float t = 1.0f / (1.0f + 0.5f * x);
    return t * exp(-x * x - 1.26551223f
                   + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
                   + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f
                   + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
}

static inline float3 reduceOverTidxj(float3 v)
{
    // lanes with equal tidxi are 8 apart inside a 32-wide SIMD-group
    v.x += simd_shuffle_xor(v.x, 8);  v.y += simd_shuffle_xor(v.y, 8);  v.z += simd_shuffle_xor(v.z, 8);
    v.x += simd_shuffle_xor(v.x, 16); v.y += simd_shuffle_xor(v.y, 16); v.z += simd_shuffle_xor(v.z, 16);
    return v;
}

static inline float3 reduceOverTidxi(float3 v)
{
    // the 8 lanes of one tidxj are contiguous
    for (ushort o = 1; o < 8; o <<= 1)
    {
        v.x += simd_shuffle_xor(v.x, o); v.y += simd_shuffle_xor(v.y, o); v.z += simd_shuffle_xor(v.z, o);
    }
    return v;
}

static inline void atomicAdd3(device atomic_float* f, int a, float3 v)
{
    atomic_fetch_add_explicit(&f[3 * a],     v.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&f[3 * a + 1], v.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&f[3 * a + 2], v.z, memory_order_relaxed);
}

kernel void nbnxm_kernel(device const float4*   xq        [[buffer(0)]],
                         device atomic_float*   f         [[buffer(1)]],
                         device float2*         eOut      [[buffer(2)]], // (E_lj, E_el) per SIMD-group
                         device atomic_float*   fshift    [[buffer(3)]],
                         device const int*      atomTypes [[buffer(4)]],
                         device const float*    shiftVec  [[buffer(5)]],
                         device const float2*   nbfp      [[buffer(6)]], // (6*C6, 12*C12)
                         device const float2*   nbfpComb  [[buffer(7)]], // sqrt(6*C6_ii) for LJ-PME
                         device const Sci*      plSci     [[buffer(8)]],
                         device const CjPacked* plCj      [[buffer(9)]],
                         device const Excl*     excl      [[buffer(10)]],
                         constant NbParams&     nbp       [[buffer(11)]],
                         uint  bidx  [[threadgroup_position_in_grid]],
                         uint  tidx  [[thread_index_in_threadgroup]],
                         uint  lane  [[thread_index_in_simdgroup]],
                         uint  widx  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 xqib[c_numClPerSupercl * c_clSize];
    threadgroup int    atib[c_numClPerSupercl * c_clSize];

    const int tidxi = tidx % c_clSize;
    const int tidxj = tidx / c_clSize;

    const Sci nbSci = plSci[bidx];
    const int sci   = nbSci.sci;

    {
        // tidx == (i-cluster within super-cluster) * 8 + tidxi
        const int    ai    = sci * c_numClPerSupercl * c_clSize + tidx;
        const float3 shift = float3(shiftVec[3 * nbSci.shift], shiftVec[3 * nbSci.shift + 1],
                                    shiftVec[3 * nbSci.shift + 2]);
        float4 xqbuf = xq[ai];
        xqbuf.xyz += shift;
        xqbuf.w *= nbp.epsfac;
        xqib[tidx] = xqbuf;
        atib[tidx] = atomTypes[ai];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 fci[c_numClPerSupercl];
    for (int i = 0; i < c_numClPerSupercl; i++) { fci[i] = 0.0f; }

    const float lje2   = nbp.ewaldCoeffLJ * nbp.ewaldCoeffLJ;
    const float lje6_6 = lje2 * lje2 * lje2 * c_oneSixth;
    const float beta2  = nbp.ewaldBeta * nbp.ewaldBeta;
    const float beta3  = beta2 * nbp.ewaldBeta;

    float eLj = 0.0f;
    float eEl = 0.0f;

    if (kCalcEnergies && nbSci.shift == c_centralShift
        && plCj[nbSci.cjPackedBegin].cj[0] == sci * c_numClPerSupercl)
    {
        // Diagonal super-cluster: self-interaction terms, spread over the tidxj threads.
        for (int i = 0; i < c_numClPerSupercl; i++)
        {
            const float qi = xqib[i * c_clSize + tidxi].w;
            eEl += qi * qi;
            if (kLjPme)
            {
                eLj += nbfp[atib[i * c_clSize + tidxi] * (nbp.numTypes + 1)].x;
            }
        }
        if (kLjPme)
        {
            eLj *= 0.5f * c_oneSixth * lje6_6 / c_clSize;
        }
        eEl /= nbp.epsfac * c_clSize;
        eEl *= (kElec == 0) ? -0.5f * nbp.cRf : -nbp.ewaldBeta * c_1SqrtPi;
    }

    const bool nonSelfInteraction = !(nbSci.shift == c_centralShift && tidxj <= tidxi);

    for (int jPacked = nbSci.cjPackedBegin; jPacked < nbSci.cjPackedEnd; jPacked++)
    {
        const uint imask = plCj[jPacked].imei[widx].imask;
        if (imask == 0u) { continue; }
        const uint wexcl = excl[plCj[jPacked].imei[widx].exclInd].pair[tidx & 31];

        for (int jm = 0; jm < c_jGroupSize; jm++)
        {
            if (!(imask & (c_superClMask << (jm * c_numClPerSupercl)))) { continue; }

            uint      maskJi = 1u << (jm * c_numClPerSupercl);
            const int cj     = plCj[jPacked].cj[jm];
            const int aj     = cj * c_clSize + tidxj;
            const float4 xqj = xq[aj];
            const int    typej = atomTypes[aj];
            float3 fcj = 0.0f;

            for (int i = 0; i < c_numClPerSupercl; i++, maskJi += maskJi)
            {
                if (!(imask & maskJi)) { continue; }
                const int    ci   = sci * c_numClPerSupercl + i;
                const float4 xqi  = xqib[i * c_clSize + tidxi];
                const float3 rv   = xqi.xyz - xqj.xyz;
                float        r2   = dot(rv, rv);
                const float  intBit = (wexcl & maskJi) ? 1.0f : 0.0f;

                if (r2 < nbp.rcoulombSq && (nonSelfInteraction || ci != cj))
                {
                    const int    typei = atib[i * c_clSize + tidxi];
                    const float2 c6c12 = nbfp[nbp.numTypes * typei + typej];

                    r2 = max(r2, c_minDist2);
                    const float invR  = rsqrt(r2);
                    const float invR2 = invR * invR;
                    float       invR6 = invR2 * invR2 * invR2 * intBit;

                    float fInvr = invR6 * (c6c12.y * invR6 - c6c12.x) * invR2;
                    float eLjP  = 0.0f;
                    if (kCalcEnergies)
                    {
                        eLjP = intBit * (c6c12.y * (invR6 * invR6 + nbp.repulsionCpot) * c_oneTwelfth
                                         - c6c12.x * (invR6 + nbp.dispersionCpot) * c_oneSixth);
                    }
                    if (kLjPme)
                    {
                        const float c6grid  = nbfpComb[typei].x * nbfpComb[typej].x;
                        const float invR6nm = invR2 * invR2 * invR2;
                        const float cr2     = lje2 * r2;
                        const float expmcr2 = exp(-cr2);
                        const float poly    = 1.0f + cr2 + 0.5f * cr2 * cr2;
                        fInvr += c6grid * (invR6nm - expmcr2 * (invR6nm * poly + lje6_6)) * invR2;
                        if (kCalcEnergies)
                        {
                            eLjP += c_oneSixth * c6grid
                                    * (invR6nm * (1.0f - expmcr2 * poly) + nbp.shLJEwald * intBit);
                        }
                    }
                    eLj += eLjP;

                    const float qq = xqi.w * xqj.w;
                    if (kElec == 0)
                    {
                        fInvr += qq * (intBit * invR2 * invR - nbp.twoKrf);
                        if (kCalcEnergies)
                        {
                            eEl += qq * (intBit * invR + 0.5f * nbp.twoKrf * r2 - nbp.cRf);
                        }
                    }
                    else
                    {
                        fInvr += qq * (intBit * invR2 * invR + pmecorrF(beta2 * r2) * beta3);
                        if (kCalcEnergies)
                        {
                            // int_bit - erf(x) == int_bit - 1 + erfc(x)
                            const float erfcV = erfcPos(r2 * invR * nbp.ewaldBeta);
                            eEl += qq * (invR * (intBit - 1.0f + erfcV) - intBit * nbp.shEwald);
                        }
                    }

                    const float3 fij = rv * fInvr;
                    fcj -= fij;
                    fci[i] += fij;
                }
            }
            // j-force: sum the 8 i-atom contributions held by the 8 lanes of this tidxj.
            fcj = reduceOverTidxi(fcj);
            if (tidxi == 0) { atomicAdd3(f, aj, fcj); }
        }
    }

    // i-forces: sum over the 4 tidxj of this SIMD-group; both SIMD-groups add atomically.
    float3 fShiftBuf = 0.0f;
    for (int i = 0; i < c_numClPerSupercl; i++)
    {
        const float3 v = reduceOverTidxj(fci[i]);
        if (lane < uint(c_clSize))
        {
            atomicAdd3(f, (sci * c_numClPerSupercl + i) * c_clSize + tidxi, v);
        }
        fShiftBuf += v;
    }
    if (nbp.calcFshift != 0 && nbSci.shift != c_centralShift)
    {
        fShiftBuf = reduceOverTidxi(fShiftBuf);
        if (lane == 0) { atomicAdd3(fshift, nbSci.shift, fShiftBuf); }
    }

    if (kCalcEnergies)
    {
        eLj = simd_sum(eLj);
        eEl = simd_sum(eEl);
        if (lane == 0) { eOut[bidx * 2 + widx] = float2(eLj, eEl); }
    }
}

// Rolling pair-list pruning (GROMACS nbnxn_kernel_prune[_rolling]_opencl).
kernel void nbnxm_prune(device const float4*   xq             [[buffer(0)]],
                        device const float*    shiftVec       [[buffer(1)]],
                        device const Sci*      plSci          [[buffer(2)]],
                        device CjPacked*       plCj           [[buffer(3)]],
                        device uint*           prePrunedImask [[buffer(4)]],
                        constant NbParams&     nbp            [[buffer(5)]],
                        constant int&          numParts       [[buffer(6)]],
                        constant int&          part           [[buffer(7)]],
                        constant int&          numSci         [[buffer(8)]],
                        uint  bidx  [[threadgroup_position_in_grid]],
                        uint  tidx  [[thread_index_in_threadgroup]],
                        uint  widx  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 xib[c_numClPerSupercl * c_clSize];

    const int sciIndex = int(bidx) * numParts + part;
    if (sciIndex >= numSci) { return; } // uniform over the threadgroup

    const int tidxi = tidx % c_clSize;
    const int tidxj = tidx / c_clSize;

    const Sci nbSci = plSci[sciIndex];
    const int sci   = nbSci.sci;
    {
        const int ai = sci * c_numClPerSupercl * c_clSize + tidx;
        float4 x = xq[ai];
        x.xyz += float3(shiftVec[3 * nbSci.shift], shiftVec[3 * nbSci.shift + 1],
                        shiftVec[3 * nbSci.shift + 2]);
        xib[tidx] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int jPacked = nbSci.cjPackedBegin; jPacked < nbSci.cjPackedEnd; jPacked++)
    {
        uint imaskFull, imaskCheck, imaskNew;
        if (kFreshList)
        {
            imaskFull  = plCj[jPacked].imei[widx].imask;
            imaskCheck = imaskFull;
            imaskNew   = 0u;
        }
        else
        {
            imaskFull  = prePrunedImask[jPacked * 2 + widx];
            imaskNew   = plCj[jPacked].imei[widx].imask;
            imaskCheck = imaskNew ^ imaskFull;
        }
        if (imaskCheck == 0u) { continue; }

        for (int jm = 0; jm < c_jGroupSize; jm++)
        {
            if (!(imaskCheck & (c_superClMask << (jm * c_numClPerSupercl)))) { continue; }
            uint         maskJi = 1u << (jm * c_numClPerSupercl);
            const int    cj     = plCj[jPacked].cj[jm];
            const float3 xj     = xq[cj * c_clSize + tidxj].xyz;
            for (int i = 0; i < c_numClPerSupercl; i++, maskJi += maskJi)
            {
                if (!(imaskCheck & maskJi)) { continue; }
                const float3 rv = xib[i * c_clSize + tidxi].xyz - xj;
                const float  r2 = dot(rv, rv);
                if (kFreshList && !simd_any(r2 < nbp.rlistOuterSq)) { imaskFull &= ~maskJi; }
                if (simd_any(r2 < nbp.rlistInnerSq)) { imaskNew |= maskJi; }
            }
        }
        if (kFreshList) { prePrunedImask[jPacked * 2 + widx] = imaskFull; }
        plCj[jPacked].imei[widx].imask = imaskNew;
    }
}
