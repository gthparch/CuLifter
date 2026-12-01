#pragma once
#include <cstdint>
#include <iostream>
#include <vector>
#include <cuda_driver_helpers.h>

template <class T>
static CUdeviceptr upload(const std::vector<T> &host) {
    CUdeviceptr device{};
    auto bytes = host.size() * sizeof(T);
    CUCHK(cuMemAlloc(&device, bytes));
    CUCHK(cuMemcpyHtoD(device, host.data(), bytes));
    return device;
}

template <class T>
static uint64_t read_hash(CUdeviceptr device, std::vector<T> &host) {
    size_t bytes = host.size() * sizeof(T);
    CUCHK(cuMemcpyDtoH(host.data(), device, bytes));
    CUCHK(cuMemFree(device));
    auto *p = reinterpret_cast<const uint8_t *>(host.data());
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
    return hash;
}

template <class T>
static int check_buffers(CUdeviceptr a, std::vector<T> &input, CUdeviceptr b,
                         std::vector<T> &output, uint64_t expected_in, uint64_t expected_out) {
    auto in = read_hash(a, input);
    auto out = read_hash(b, output);
    std::cout << std::hex << "input=" << in << " output=" << out << '\n';
    if (in != expected_in || out != expected_out) return 1;
    std::cout << "TEST PASSED\n";
    return 0;
}

static inline int run_roi(const char *image, const char *name, int w, int h,
                          uint64_t expected_out, uint64_t expected_in) {
    CuDriverSession session;
    auto fn = session.loadKernel(image, name);
    std::vector<uint8_t> in(w * h, 0x80), out(3 * w * h);
    struct Image { CUdeviceptr channels[4]; size_t pitch[4]; };
    struct Size { int width, height; } roi{w, h};
    Image a{{upload(in)}, {size_t(w)}}, b{{upload(out)}, {size_t(w) * 3}};
    void *args[] = {&a, &roi, &b, &roi};
    CUCHK(cuLaunchKernel(fn, (w + 31) / 32, (h + 7) / 8, 1, 32, 8, 1, 0, nullptr, args, nullptr));
    CUCHK(cuCtxSynchronize());
    return check_buffers(a.channels[0], in, b.channels[0], out, expected_in, expected_out);
}
