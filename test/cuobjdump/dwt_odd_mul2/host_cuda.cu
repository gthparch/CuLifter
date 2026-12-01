#include "jpeg_fixture.h"

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    unsigned n = 32;
    size_t stride = n * 4;
    std::vector<int> src(stride * 64, 1), dst(stride * 64, 0);
    CuDriverSession session;
    auto fn = session.loadKernel(argv[1], "_ZN8nvjpeg2k20inverse_dwt_odd_mul2ILi0EEEvPKimPimj");
    auto a = upload(src), b = upload(dst);
    void *args[] = {&a, &stride, &b, &stride, &n};
    CUCHK(cuLaunchKernel(fn, 1, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    CUCHK(cuCtxSynchronize());
    return check_buffers(a, src, b, dst, 0x42a3198e69da0383ULL, 0x65113f0ed3e20383ULL);
}
