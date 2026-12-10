// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/gpu/sycl/image.h>

#include <pbrt/options.h>
#include <pbrt/util/error.h>
#include <pbrt/util/stats.h>

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace pbrt {

STAT_MEMORY_COUNTER("Memory/SYCL bindless images", syclImageBytes);

namespace {

namespace syclexp = pbrt_sycl::ext::oneapi::experimental;

struct ImageLevelResources {
    ImageLevelResources(const syclexp::image_descriptor &desc,
                        const pbrt_sycl::queue &queue)
        : queue(queue), memory(desc, queue) {}

    ~ImageLevelResources() {
        if (handles.sampled.raw_handle)
            syclexp::destroy_image_handle(handles.sampled, queue);
        if (handles.fetched.raw_handle)
            syclexp::destroy_image_handle(handles.fetched, queue);
    }

    pbrt_sycl::queue queue;
    syclexp::image_mem memory;
    SYCLImageLevel handles;
};

struct ImageResources {
    explicit ImageResources(const pbrt_sycl::queue &queue) : queue(queue) {}
    ~ImageResources() {
        if (deviceLevels)
            pbrt_sycl::free(deviceLevels, queue);
    }

    pbrt_sycl::queue queue;
    std::vector<std::unique_ptr<ImageLevelResources>> levels;
    SYCLImageLevel *deviceLevels = nullptr;
};

std::mutex imageResourcesMutex;
std::vector<std::unique_ptr<ImageResources>> imageResources;

void RequireBindlessImages() {
    static const bool checked = [] {
        const char *setting = std::getenv("PBRT_SYCL_BINDLESS_IMAGES");
        if (setting && std::string(setting) != "1")
            ErrorExit("SYCL software image sampling is no longer compiled into device "
                      "code. Remove PBRT_SYCL_BINDLESS_IMAGES or set it to 1.");
        if (!GetSYCLQueue().get_device().has(
                pbrt_sycl::aspect::ext_oneapi_bindless_images))
            ErrorExit("SYCL imagemaps require sycl_ext_oneapi_bindless_images, "
                      "which the selected device does not support.");
        LOG_VERBOSE("SYCL image sampling: bindless per-level images; pbrt LOD and EWA");
        return true;
    }();
    (void)checked;
}

}  // namespace

const SYCLImageLevel *CreateSYCLImageLevels(pstd::span<const Image> pyramid,
                                            WrapMode wrapMode) {
    if (!Options->useGPU || Options->gpuBackend != GPUBackend::SYCL)
        return nullptr;

    RequireBindlessImages();
    auto &queue = GetSYCLQueue();
    auto resources = std::make_unique<ImageResources>(queue);
    std::vector<SYCLImageLevel> handles;
    pbrt_sycl::addressing_mode addressing;
    switch (wrapMode) {
    case WrapMode::Repeat:
        addressing = pbrt_sycl::addressing_mode::repeat;
        break;
    case WrapMode::Black:
        addressing = pbrt_sycl::addressing_mode::clamp;
        break;
    case WrapMode::Clamp:
    case WrapMode::OctahedralSphere:
        addressing = pbrt_sycl::addressing_mode::clamp_to_edge;
        break;
    default:
        ErrorExit("Unhandled SYCL image wrap mode.");
    }
    syclexp::bindless_image_sampler sampler{
        addressing, pbrt_sycl::coordinate_normalization_mode::normalized,
        pbrt_sycl::filtering_mode::linear};

    for (const Image &image : pyramid) {
        Point2i resolution = image.Resolution();
        int nc = image.NChannels();
        CHECK(nc == 1 || nc == 3 || nc == 4);
        int storageChannels = nc == 1 ? 1 : 4;
        // Custom gamma decoding can produce values below fp16's range.
        bool useHalf = image.Format() == PixelFormat::Half ||
                       (image.Format() == PixelFormat::U256 &&
                        !image.Encoding().Is<GammaColorEncoding>());
        syclexp::image_descriptor desc{
            pbrt_sycl::range<2>{size_t(resolution.x), size_t(resolution.y)},
            unsigned(storageChannels),
            useHalf ? pbrt_sycl::image_channel_type::fp16
                    : pbrt_sycl::image_channel_type::fp32};
        size_t count = size_t(resolution.x) * resolution.y * storageChannels;
        std::vector<Half> halfPixels(useHalf ? count : 0);
        std::vector<float> floatPixels(useHalf ? 0 : count);
        auto store = [&](size_t offset, float value) {
            if (useHalf)
                halfPixels[offset] = Half(value);
            else
                floatPixels[offset] = value;
        };
        // Decode color values before hardware filtering, not after interpolation.
        for (int y = 0; y < resolution.y; ++y)
            for (int x = 0; x < resolution.x; ++x) {
                size_t offset = (size_t(y) * resolution.x + x) * storageChannels;
                for (int c = 0; c < nc; ++c)
                    store(offset + c, image.GetChannel({x, y}, c));
                if (nc == 3)
                    store(offset + 3, 1);
            }

        // Concurrent bindless creation in the Level Zero adapter can leave
        // sampled handles that fail during destruction. Keep pixel decoding parallel.
        std::lock_guard<std::mutex> lock(imageResourcesMutex);
        auto level = std::make_unique<ImageLevelResources>(desc, queue);
        const void *pixels = useHalf ? static_cast<const void *>(halfPixels.data())
                                     : static_cast<const void *>(floatPixels.data());
        queue.ext_oneapi_copy(pixels, level->memory.get_handle(), desc).wait_and_throw();
        level->handles.sampled =
            syclexp::create_image(level->memory, sampler, desc, queue);
        level->handles.fetched = syclexp::create_image(level->memory, desc, queue);
        handles.push_back(level->handles);
        resources->levels.push_back(std::move(level));
        syclImageBytes += count * (useHalf ? sizeof(Half) : sizeof(float));
    }

    resources->deviceLevels =
        pbrt_sycl::malloc_device<SYCLImageLevel>(handles.size(), queue);
    if (!resources->deviceLevels)
        ErrorExit("Unable to allocate SYCL bindless image handle table.");
    queue
        .memcpy(resources->deviceLevels, handles.data(),
                handles.size() * sizeof(SYCLImageLevel))
        .wait_and_throw();
    const SYCLImageLevel *result = resources->deviceLevels;
    LOG_VERBOSE("Created SYCL bindless image with %d mip levels", int(handles.size()));
    std::lock_guard<std::mutex> lock(imageResourcesMutex);
    imageResources.push_back(std::move(resources));
    return result;
}

void FreeSYCLImageResources() {
    std::lock_guard<std::mutex> lock(imageResourcesMutex);
    if (imageResources.empty())
        return;
    SYCLWait();
    imageResources.clear();
}

}  // namespace pbrt
