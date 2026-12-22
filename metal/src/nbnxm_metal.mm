// SPDX-License-Identifier: LGPL-2.1-or-later
#include "gmx_metal/nbnxm.h"
#include "nbnxm_metal_source.h" // generated: kNbnxmMetalSource

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

namespace gmx_metal
{
namespace
{
// Must match NbParams in kernels/nbnxm.metal.
struct NbParams
{
    int32_t numTypes;
    float   epsfac;
    float   rcoulombSq;
    float   twoKrf;
    float   cRf;
    float   ewaldBeta;
    float   shEwald;
    float   ewaldCoeffLJ;
    float   shLJEwald;
    float   repulsionCpot;
    float   dispersionCpot;
    float   rlistOuterSq;
    float   rlistInnerSq;
    int32_t calcFshift;
};

[[noreturn]] void fail(const char* what, NSError* err)
{
    throw std::runtime_error(std::string(what) + (err ? std::string(": ") + err.localizedDescription.UTF8String : ""));
}

template<typename T>
id<MTLBuffer> upload(id<MTLDevice> dev, const std::vector<T>& v)
{
    // Metal refuses zero-length buffers.
    const size_t bytes = std::max<size_t>(sizeof(T), v.size() * sizeof(T));
    id<MTLBuffer> b    = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!v.empty())
    {
        std::memcpy(b.contents, v.data(), v.size() * sizeof(T));
    }
    return b;
}
} // namespace

struct MetalNbnxm::Impl
{
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      library = nil;
    std::map<std::tuple<int, bool, bool>, id<MTLComputePipelineState>> nbPipelines;
    std::map<bool, id<MTLComputePipelineState>>                        prunePipelines;

    // list and atom data
    Pairlist      list;
    NbnxmParams   params;
    NbParams      gpuParams{};
    id<MTLBuffer> xq, f, eOut, fshift, types, shiftVec, nbfp, nbfpComb, sci, cjPacked, excl, prePruned;
    bool          haveFreshList = false;
    int           rollingPart   = 0;
    double        lastPruneMs   = 0;

    id<MTLComputePipelineState> pipeline(const char* name, MTLFunctionConstantValues* fcv)
    {
        NSError*        err = nil;
        id<MTLFunction> fn  = [library newFunctionWithName:@(name) constantValues:fcv error:&err];
        if (!fn)
        {
            fail("Metal function specialization failed", err);
        }
        id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!ps)
        {
            fail("Metal pipeline creation failed", err);
        }
        if (ps.threadExecutionWidth != 32)
        {
            throw std::runtime_error("gmx_metal NBNXM kernels need a SIMD-group width of 32");
        }
        return ps;
    }

    id<MTLComputePipelineState> nbPipeline(int elec, bool ljpme, bool energies)
    {
        auto key = std::make_tuple(elec, ljpme, energies);
        auto it  = nbPipelines.find(key);
        if (it != nbPipelines.end())
        {
            return it->second;
        }
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        bool                       no  = false;
        [fcv setConstantValue:&elec type:MTLDataTypeInt atIndex:0];
        [fcv setConstantValue:&ljpme type:MTLDataTypeBool atIndex:1];
        [fcv setConstantValue:&energies type:MTLDataTypeBool atIndex:2];
        [fcv setConstantValue:&no type:MTLDataTypeBool atIndex:3];
        return nbPipelines[key] = pipeline("nbnxm_kernel", fcv);
    }

    id<MTLComputePipelineState> prunePipeline(bool fresh)
    {
        auto it = prunePipelines.find(fresh);
        if (it != prunePipelines.end())
        {
            return it->second;
        }
        MTLFunctionConstantValues* fcv  = [MTLFunctionConstantValues new];
        int                        zero = 0;
        bool                       no   = false;
        [fcv setConstantValue:&zero type:MTLDataTypeInt atIndex:0];
        [fcv setConstantValue:&no type:MTLDataTypeBool atIndex:1];
        [fcv setConstantValue:&no type:MTLDataTypeBool atIndex:2];
        [fcv setConstantValue:&fresh type:MTLDataTypeBool atIndex:3];
        return prunePipelines[fresh] = pipeline("nbnxm_prune", fcv);
    }
};

MetalNbnxm::MetalNbnxm() : impl_(std::make_unique<Impl>())
{
    @autoreleasepool
    {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device)
        {
            throw std::runtime_error("No Metal device available");
        }
        NSError*           err  = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode           = MTLMathModeFast;
        opts.languageVersion    = MTLLanguageVersion3_1; // atomic_float
        impl_->library = [impl_->device newLibraryWithSource:@(kNbnxmMetalSource) options:opts error:&err];
        if (!impl_->library)
        {
            fail("Metal NBNXM kernel compile failed", err);
        }
        impl_->queue = [impl_->device newCommandQueue];
    }
}

MetalNbnxm::~MetalNbnxm() = default;

void MetalNbnxm::setPairlist(const Pairlist& list, const System& sys, const NbnxmParams& p)
{
    @autoreleasepool
    {
        Impl& m  = *impl_;
        m.list   = list;
        m.params = p;
        const auto c = nbnxmConstants(p);
        const int  T = sys.numTypes + 1; // + filler type

        std::vector<float> nbfp(2 * T * T, 0.0F), comb(2 * T, 0.0F);
        for (int a = 0; a < sys.numTypes; ++a)
        {
            for (int b = 0; b < sys.numTypes; ++b)
            {
                nbfp[2 * (a * T + b)]     = 6.0F * sys.c6[a * sys.numTypes + b];
                nbfp[2 * (a * T + b) + 1] = 12.0F * sys.c12[a * sys.numTypes + b];
            }
            comb[2 * a] = std::sqrt(6.0F * sys.c6[a * sys.numTypes + a]);
        }

        m.gpuParams = NbParams{ T,
                                float(c.epsfac),
                                p.rcut * p.rcut,
                                float(2 * c.krf),
                                float(c.crf),
                                float(c.ewaldCoeffQ),
                                float(c.shEwald),
                                float(c.ewaldCoeffLJ),
                                float(c.shLJEwald),
                                float(c.repulsionShift),
                                float(c.dispersionShift),
                                p.rlist * p.rlist,
                                p.rlistInner * p.rlistInner,
                                p.computeShiftForces ? 1 : 0 };

        id<MTLDevice> dev = m.device;
        m.xq        = upload(dev, list.xq);
        m.types     = upload(dev, list.type);
        m.shiftVec  = upload(dev, std::vector<float>(list.shiftVec.begin(), list.shiftVec.end()));
        m.nbfp      = upload(dev, nbfp);
        m.nbfpComb  = upload(dev, comb);
        m.sci       = upload(dev, list.sci);
        m.cjPacked  = upload(dev, list.cjPacked);
        m.excl      = upload(dev, list.excl);
        m.prePruned = [dev newBufferWithLength:std::max<size_t>(4, list.cjPacked.size() * 2 * sizeof(uint32_t))
                                       options:MTLResourceStorageModeShared];
        m.f      = [dev newBufferWithLength:3 * list.numAtomsPadded * sizeof(float) options:MTLResourceStorageModeShared];
        m.eOut   = [dev newBufferWithLength:std::max<size_t>(8, list.sci.size() * 2 * 2 * sizeof(float))
                                  options:MTLResourceStorageModeShared];
        m.fshift = [dev newBufferWithLength:3 * c_numShifts * sizeof(float) options:MTLResourceStorageModeShared];
        m.haveFreshList = true;
        m.rollingPart   = 0;
    }
}

void MetalNbnxm::setCoordinates(const std::vector<float>& x, const float box[3])
{
    impl_->list.updateCoordinates(x, box);
    std::memcpy(impl_->xq.contents, impl_->list.xq.data(), impl_->list.xq.size() * sizeof(float));
}

void MetalNbnxm::prune(int numParts)
{
    @autoreleasepool
    {
        Impl& m = *impl_;
        const int numSci = static_cast<int>(m.list.sci.size());
        if (numSci == 0)
        {
            return;
        }
        const bool fresh = m.haveFreshList;
        if (fresh)
        {
            numParts = 1;
        }
        const int part    = fresh ? 0 : m.rollingPart;
        const int numTg   = (numSci - part + numParts - 1) / numParts;

        id<MTLCommandBuffer>         cmd = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:m.prunePipeline(fresh)];
        [enc setBuffer:m.xq offset:0 atIndex:0];
        [enc setBuffer:m.shiftVec offset:0 atIndex:1];
        [enc setBuffer:m.sci offset:0 atIndex:2];
        [enc setBuffer:m.cjPacked offset:0 atIndex:3];
        [enc setBuffer:m.prePruned offset:0 atIndex:4];
        [enc setBytes:&m.gpuParams length:sizeof(NbParams) atIndex:5];
        [enc setBytes:&numParts length:sizeof(int) atIndex:6];
        [enc setBytes:&part length:sizeof(int) atIndex:7];
        [enc setBytes:&numSci length:sizeof(int) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(numTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error)
        {
            fail("Metal prune failed", cmd.error);
        }
        m.lastPruneMs   = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
        m.haveFreshList = false;
        if (!fresh)
        {
            m.rollingPart = (m.rollingPart + 1) % numParts;
        }
    }
}

NbnxmResult MetalNbnxm::compute()
{
    @autoreleasepool
    {
        Impl& m = *impl_;
        if (m.haveFreshList)
        {
            prune(1); // the kernel expects an rlistInner-pruned list
        }
        const int numSci = static_cast<int>(m.list.sci.size());
        std::memset(m.f.contents, 0, m.f.length);
        std::memset(m.fshift.contents, 0, m.fshift.length);
        std::memset(m.eOut.contents, 0, m.eOut.length);

        const int  elec = m.params.coulomb == CoulombType::Ewald ? 1 : 0;
        const bool lj   = m.params.vdw == VdwType::LJPme;

        id<MTLCommandBuffer> cmd = [m.queue commandBuffer];
        if (numSci > 0)
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:m.nbPipeline(elec, lj, m.params.computeEnergies)];
            id<MTLBuffer> bufs[] = { m.xq, m.f, m.eOut, m.fshift, m.types, m.shiftVec,
                                     m.nbfp, m.nbfpComb, m.sci, m.cjPacked, m.excl };
            for (int k = 0; k < 11; ++k)
            {
                [enc setBuffer:bufs[k] offset:0 atIndex:k];
            }
            [enc setBytes:&m.gpuParams length:sizeof(NbParams) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(numSci, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error)
        {
            fail("Metal NBNXM kernel failed", cmd.error);
        }

        NbnxmResult res;
        res.gpuMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
        const auto* f  = static_cast<const float*>(m.f.contents);
        const auto* xq = m.list.xq.data();
        res.f.assign(3 * m.list.numAtomsReal, 0.0F);
        for (int s = 0; s < m.list.numAtomsPadded; ++s)
        {
            const int a = m.list.atomIndex[s];
            for (int d = 0; d < 3; ++d)
            {
                if (a >= 0)
                {
                    res.f[3 * a + d] = f[3 * s + d];
                }
                for (int e = 0; e < 3; ++e)
                {
                    res.virial[3 * d + e] -= 0.5 * double(xq[4 * s + d]) * f[3 * s + e];
                }
            }
        }
        const auto* fsh = static_cast<const float*>(m.fshift.contents);
        if (m.params.computeShiftForces)
        {
            for (int is = 0; is < c_numShifts; ++is)
            {
                for (int d = 0; d < 3; ++d)
                {
                    for (int e = 0; e < 3; ++e)
                    {
                        res.virial[3 * d + e] -= 0.5 * double(m.list.shiftVec[3 * is + d]) * fsh[3 * is + e];
                    }
                }
            }
        }
        if (m.params.computeEnergies)
        {
            const auto* e = static_cast<const float*>(m.eOut.contents);
            for (int k = 0; k < 2 * numSci; ++k)
            {
                res.eLJ += e[2 * k];
                res.eCoul += e[2 * k + 1];
            }
        }
        return res;
    }
}

int MetalNbnxm::numInnerClusterPairs() const
{
    int         n  = 0;
    const auto* cj = static_cast<const CjPacked*>(impl_->cjPacked.contents);
    for (size_t k = 0; k < impl_->list.cjPacked.size(); ++k)
    {
        n += __builtin_popcount(cj[k].imei[0].imask | cj[k].imei[1].imask);
    }
    return n;
}

double MetalNbnxm::lastPruneMs() const
{
    return impl_->lastPruneMs;
}

} // namespace gmx_metal
