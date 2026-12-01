#include "jpeg_fixture.h"

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    return run_roi(argv[1],
        "_ZN6nvjpeg26ycbcr_to_format_kernel_roiIL25nvjpegChromaSubsampling_t6ELb0EL20nvjpegOutputFormat_t3ENS_26ConvertToFormatDispatchROI12LaunchParamsILi32ELi8EEEEEv13nvjpegImage_t8NppiSizeS6_S7_",
        64, 64, 0x4b404aa0a9cf4383ULL, 0xcae2b824a5adc383ULL);
}
