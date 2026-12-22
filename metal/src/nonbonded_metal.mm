// SPDX-License-Identifier: LGPL-2.1-or-later
#include "gmx_metal/nonbonded.h"
#include "rf_constants.h"
#include "nonbonded_metal_source.h" // generated: kNonbondedMetalSource

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>

#include <algorithm>
#include <stdexcept>

namespace gmx_metal
{
namespace
{
// Must match NbParams in kernels/nonbonded.metal (float3 is 16-byte aligned there).
struct NbParams
{
    simd_float3 box;
    float       rcut2;
    float       epsfac;
    float       krf;
    float       crf;
    uint32_t    numAtoms;
    uint32_t    numTypes;
};

id<MTLBuffer> makeBuffer(id<MTLDevice> dev, const void* data, size_t bytes)
{
    return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}
} // namespace

struct MetalNonbonded::Impl
{
    id<MTLDevice>               device   = nil;
    id<MTLCommandQueue>         queue    = nil;
    id<MTLComputePipelineState> pipeline = nil;
};

bool MetalNonbonded::available()
{
    @autoreleasepool
    {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}

MetalNonbonded::MetalNonbonded() : impl_(std::make_unique<Impl>())
{
    @autoreleasepool
    {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device)
        {
            throw std::runtime_error("No Metal device available");
        }
        NSError*            err  = nil;
        MTLCompileOptions*  opts = [MTLCompileOptions new];
        opts.mathMode            = MTLMathModeFast;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:@(kNonbondedMetalSource)
                                                         options:opts
                                                           error:&err];
        if (!lib)
        {
            throw std::runtime_error(std::string("Metal kernel compile failed: ")
                                     + err.localizedDescription.UTF8String);
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"nonbonded_rf"];
        impl_->pipeline    = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
        if (!impl_->pipeline)
        {
            throw std::runtime_error(std::string("Metal pipeline creation failed: ")
                                     + err.localizedDescription.UTF8String);
        }
        impl_->queue = [impl_->device newCommandQueue];
    }
}

MetalNonbonded::~MetalNonbonded() = default;

std::string MetalNonbonded::deviceName() const
{
    return impl_->device.name.UTF8String;
}

Result MetalNonbonded::compute(const System& sys, const Params& p)
{
    @autoreleasepool
    {
        const uint32_t n  = static_cast<uint32_t>(sys.numAtoms());
        const uint32_t nt = static_cast<uint32_t>(sys.numTypes);

        std::vector<simd_float4> xq(n);
        for (uint32_t i = 0; i < n; ++i)
        {
            xq[i] = simd_make_float4(sys.x[3 * i], sys.x[3 * i + 1], sys.x[3 * i + 2], sys.q[i]);
        }
        std::vector<simd_float2> cc(nt * nt);
        for (uint32_t t = 0; t < nt * nt; ++t)
        {
            cc[t] = simd_make_float2(sys.c6[t], sys.c12[t]);
        }
        const auto rf = reactionFieldConstants(p);
        NbParams   prm{ simd_make_float3(sys.box[0], sys.box[1], sys.box[2]),
                      p.rcut * p.rcut,
                      static_cast<float>(c_one4PiEps0 / p.epsilonR),
                      static_cast<float>(rf.krf),
                      static_cast<float>(rf.crf),
                      n,
                      nt };

        id<MTLDevice> dev  = impl_->device;
        id<MTLBuffer> bXq  = makeBuffer(dev, xq.data(), n * sizeof(simd_float4));
        id<MTLBuffer> bTyp = makeBuffer(dev, sys.type.data(), n * sizeof(int32_t));
        id<MTLBuffer> bCc  = makeBuffer(dev, cc.data(), cc.size() * sizeof(simd_float2));
        id<MTLBuffer> bF = [dev newBufferWithLength:n * sizeof(simd_float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bE = [dev newBufferWithLength:n * sizeof(simd_float2) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer>         cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pipeline];
        [enc setBuffer:bXq offset:0 atIndex:0];
        [enc setBuffer:bTyp offset:0 atIndex:1];
        [enc setBuffer:bCc offset:0 atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setBuffer:bF offset:0 atIndex:4];
        [enc setBuffer:bE offset:0 atIndex:5];
        // The kernel's threadgroup tile holds 256 atoms.
        NSUInteger tg = std::min<NSUInteger>(256, impl_->pipeline.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error)
        {
            throw std::runtime_error(std::string("Metal command failed: ")
                                     + cmd.error.localizedDescription.UTF8String);
        }

        Result res;
        res.gpuMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
        res.f.resize(3 * n);
        const auto* f = static_cast<const simd_float4*>(bF.contents);
        const auto* e = static_cast<const simd_float2*>(bE.contents);
        for (uint32_t i = 0; i < n; ++i)
        {
            res.f[3 * i]     = f[i].x;
            res.f[3 * i + 1] = f[i].y;
            res.f[3 * i + 2] = f[i].z;
            res.eLJ += e[i].x;
            res.eCoul += e[i].y;
        }
        return res;
    }
}

} // namespace gmx_metal
