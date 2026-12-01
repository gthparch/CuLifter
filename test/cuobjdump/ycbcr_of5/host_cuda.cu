#include "jpeg_fixture.h"

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    return run_roi(argv[1],
        "_ZN6nvjpeg26ycbcr_to_format_kernel_roiIL25nvjpegChromaSubsampling_t6ELb0EL20nvjpegOutputFormat_t5ENS_26ConvertToFormatDispatchROI12LaunchParamsILi32ELi8EEEEEv13nvjpegImage_t8NppiSizeS6_S7_",
        480, 320, 0x1a5bcfc145f96383ULL, 0xb795fb241b112383ULL);
}
