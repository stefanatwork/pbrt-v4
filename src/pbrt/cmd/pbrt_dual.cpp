// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

int main(int argc, char *argv[]) {
    std::string backend = "optix";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.empty() || arg[0] != '-')
            continue;
        size_t equals = arg.find('=');
        std::string name = arg.substr(0, equals);
        name.erase(std::remove_if(name.begin(), name.end(),
                                  [](char c) { return c == '-' || c == '_'; }),
                   name.end());
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (name != "gpubackend")
            continue;
        if (equals != std::string::npos)
            backend = arg.substr(equals + 1);
        else if (i + 1 < argc)
            backend = argv[++i];
        else {
            std::fprintf(stderr, "Missing value after --gpu-backend.\n");
            return 1;
        }
    }
    if (backend != "optix" && backend != "sycl") {
        std::fprintf(stderr, "Unknown GPU backend \"%s\"; expected optix or sycl.\n",
                     backend.c_str());
        return 1;
    }

    std::error_code error;
    auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) {
        std::fprintf(stderr, "Unable to locate the pbrt executable: %s\n",
                     error.message().c_str());
        return 1;
    }
    auto module = executable.parent_path() / "backends" /
                  ("libpbrt_backend_" + backend + ".so");
    void *handle = dlopen(module.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "Unable to load %s backend from %s: %s\n",
                     backend.c_str(), module.c_str(), dlerror());
        return 1;
    }
    using BackendMain = int (*)(int, char **);
    auto entry = reinterpret_cast<BackendMain>(dlsym(handle, "PBRTBackendMain"));
    if (!entry) {
        std::fprintf(stderr, "Backend %s is missing PBRTBackendMain: %s\n",
                     module.c_str(), dlerror());
        return 1;
    }

    // Keep the module loaded through process teardown: its GPU runtimes and
    // static objects may still need one another during global destruction.
    return entry(argc, argv);
}
