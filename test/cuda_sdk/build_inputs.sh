#!/usr/bin/env bash
# build_inputs.sh sdk OUT
# build_inputs.sh libraries OUT /path/to/libcublas.so.13 /path/to/cuDNN/lib
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:?select sdk or libraries}
out=$(realpath -m "${2:?supply a new output directory}")
bin="${CUDA_PATH:?select CUDA Toolkit 13.2}/bin"
grep -Eq '^#define CUDA_VERSION +13020$' "$CUDA_PATH/include/cuda.h"
if [[ $mode == libraries ]]; then
    blas=$(realpath -ms "${3:?supply libcublas.so.13}")
    cudnn=$(realpath -e "${4:?supply the cuDNN library directory}")
fi
mkdir "$out"
cd "$out"
mkdir cubins
exec > >(tee generate.log) 2>&1
set -x
"$bin/nvcc" --version
"$bin/ptxas" --version
"$bin/cuobjdump" --version
export NVDISASM_PATH="$bin"
if [[ $mode == sdk ]]; then
    for elf in "$here"/elf/*_sm90.elf; do
        example=$(basename "$elf" _sm90.elf)
        "$bin/nvcc" -arch=sm_90 -cubin "$here/../cuobjdump/$example/$example.cu" -o "cubins/${example}_sm90.cubin"
    done
elif [[ $mode == libraries ]]; then
    # Select a real, independently launchable entry in each published PTX
    # module. Module 1 of the CNN library contains no entry.
    assemble() {
        local lib=$1 ptx=$2 symbol=$3 arch
        "$bin/cuobjdump" --extract-ptx "$ptx" "$lib"
        arch=$(awk '$1 == ".target" {print $2; exit}' "$ptx")
        "$bin/ptxas" -arch="$arch" --entry "$symbol" "$ptx" -o "cubins/${ptx%.ptx}.cubin"
    }
    sha256sum "$blas" "$cudnn"/libcudnn_{adv,cnn,ops}.so.9
    assemble "$blas" libcublas.so.1.sm_120.ptx _Z18scal_64addr_kernelIffLi1ELb1ELi6ELi5ELi5ELi3EEv21cublasTransposeParamsIT0_EPKT_PS3_PKS1_
    assemble "$cudnn/libcudnn_adv.so.9" libcudnn_adv.so.1.sm_121.ptx _Z19applyGemmBiasKernelIfffLb0EEviiPKT_S2_PT0_ii
    assemble "$cudnn/libcudnn_cnn.so.9" libcudnn_cnn.so.2.sm_121.ptx _ZN4xmma16setScaleInternalEP6__halfi
    assemble "$cudnn/libcudnn_ops.so.9" libcudnn_ops.so.1.sm_121.ptx _ZN5cudnn12bn_pointwiseIffLb1ELi2EEEvT0_S1_17cudnnTensorStructPKT_S2_PS3_S2_PKS1_S8_dPS1_S9_b
else
    exit 2
fi
sha256sum cubins/*.cubin > SHA256SUMS
