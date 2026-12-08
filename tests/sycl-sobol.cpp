// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/samplers.h>
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

class SharedResource : public pstd::pmr::memory_resource {
  public:
    explicit SharedResource(sycl::queue &queue) : queue(queue) {}
    ~SharedResource() {
        for (void *p : allocations)
            sycl::free(p, queue);
    }

  private:
    void *do_allocate(size_t size, size_t alignment) override {
        void *p = sycl::aligned_alloc_shared(alignment, size, queue);
        if (!p)
            throw std::bad_alloc();
        allocations.push_back(p);
        return p;
    }
    void do_deallocate(void *, size_t, size_t) override {}
    bool do_is_equal(const memory_resource &other) const noexcept override {
        return this == &other;
    }
    sycl::queue &queue;
    std::vector<void *> allocations;
};

struct Samples {
    pbrt::Point2f pixel, pair;
    pbrt::Float first, last;
};

template <typename Sampler>
bool Compare(sycl::queue &queue, Samples *gpu, Sampler base, pbrt::Point2i resolution,
             const char *name, int seed, int strategy) {
    using namespace pbrt;
    constexpr int n = 64;
    queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        int i = int(id[0]), index = i % base.SamplesPerPixel();
        Point2i p((i * 131) % resolution.x, (i * 137) % resolution.y);
        Sampler s = base;
        s.StartPixelSample(p, index, (i % 32) * 2);
        gpu[i].pixel = s.GetPixel2D();
        gpu[i].first = s.Get1D();
        gpu[i].pair = s.Get2D();
        s.StartPixelSample(p, index, NSobolDimensions - 1);
        gpu[i].last = s.Get2D().x;
    }).wait_and_throw();
    for (int i = 0; i < n; ++i) {
        int index = i % base.SamplesPerPixel();
        Point2i p((i * 131) % resolution.x, (i * 137) % resolution.y);
        Sampler s = base;
        s.StartPixelSample(p, index, (i % 32) * 2);
        Samples cpu;
        cpu.pixel = s.GetPixel2D();
        cpu.first = s.Get1D();
        cpu.pair = s.Get2D();
        s.StartPixelSample(p, index, NSobolDimensions - 1);
        cpu.last = s.Get2D().x;
        auto equal = [](Float a, Float b) {
            return std::abs(a - b) <= 4 * std::numeric_limits<float>::epsilon();
        };
        if (!equal(cpu.pixel.x, gpu[i].pixel.x) || !equal(cpu.pixel.y, gpu[i].pixel.y) ||
            !equal(cpu.first, gpu[i].first) || !equal(cpu.pair.x, gpu[i].pair.x) ||
            !equal(cpu.pair.y, gpu[i].pair.y) || !equal(cpu.last, gpu[i].last)) {
            std::fprintf(stderr,
                         "%s CPU/SYCL mismatch: %dx%d spp %d seed %d strategy %d sample %d\n",
                         name, resolution.x, resolution.y, base.SamplesPerPixel(), seed,
                         strategy, i);
            std::fprintf(stderr,
                         "             pixel.x   pixel.y   first     pair.x    pair.y    last\n"
                         "CPU:        %a %a %a %a %a %a\n"
                         "SYCL:       %a %a %a %a %a %a\n",
                         double(cpu.pixel.x), double(cpu.pixel.y), double(cpu.first),
                         double(cpu.pair.x), double(cpu.pair.y), double(cpu.last),
                         double(gpu[i].pixel.x), double(gpu[i].pixel.y), double(gpu[i].first),
                         double(gpu[i].pair.x), double(gpu[i].pair.y), double(gpu[i].last));
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    using namespace pbrt;
    sycl::queue queue{sycl::gpu_selector_v};
    SharedResource resource(queue);
    Allocator alloc(&resource);
    if (argc == 2 && std::string(argv[1]) == "--invalid-index") {
        SobolSampler sampler(5, Point2i(1 << 25, 1 << 25), RandomizeStrategy::None,
                             17, alloc);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--invalid-resolution") {
        SobolSampler sampler(1, Point2i(1 << 27, 1 << 27), RandomizeStrategy::None,
                             17, alloc);
        return 0;
    }
    constexpr int n = 64;
    Samples *gpu = sycl::malloc_shared<Samples>(n, queue);
    if (!gpu)
        throw std::bad_alloc();

    for (Point2i resolution : {Point2i(1, 1), Point2i(37, 19), Point2i(1024, 800)})
        for (RandomizeStrategy strategy : {RandomizeStrategy::None,
                                           RandomizeStrategy::PermuteDigits,
                                           RandomizeStrategy::FastOwen,
                                           RandomizeStrategy::Owen})
            for (int seed : {17, -5})
                for (int spp : {32, 64}) {
                    if (!Compare(queue, gpu, SobolSampler(spp, resolution, strategy, seed, alloc),
                                 resolution, "Sobol", seed, int(strategy)) ||
                        !Compare(queue, gpu, ZSobolSampler(spp, resolution, strategy, seed, alloc),
                                 resolution, "ZSobol", seed, int(strategy)) ||
                        !Compare(queue, gpu, PaddedSobolSampler(spp, strategy, seed, alloc),
                                 resolution, "PaddedSobol", seed, int(strategy))) {
                        sycl::free(gpu, queue);
                        return 1;
                    }
                }

    for (auto [resolution, spp] :
         {std::pair{Point2i(1 << 25, 1 << 25), 4},
          std::pair{Point2i(1 << 26, 1 << 26), 1}})
        if (!Compare(queue, gpu, SobolSampler(spp, resolution, RandomizeStrategy::None,
                                              17, alloc),
                     resolution, "Sobol", 17, int(RandomizeStrategy::None))) {
            sycl::free(gpu, queue);
            return 1;
        }

    for (int spp : {1, 3, 5, 7, 16, 31, 64})
        for (int seed : {17, -5}) {
            PMJ02BNSampler base(spp, seed, alloc);
            for (Point2i resolution : {Point2i(1, 1), Point2i(37, 19), Point2i(1024, 800)})
                if (!Compare(queue, gpu, base, resolution, "PMJ02BN", seed, -1)) {
                    sycl::free(gpu, queue);
                    return 1;
                }
        }
    sycl::free(gpu, queue);
    return 0;
}
