# CUDA SDK and library cubin recovery

Run `bash test/cuda_sdk/run.sh` to pair the 19 tracked SM90 SDK ELF dumps with their SASS. Pass a directory to disassemble and lift every raw cubin there, or pass individual cubin paths. Each input gets a new output directory. The runner requires every disassembled function to be defined in verified IR, a defined NVVM kernel annotation for the NVVM backend, and zero unsupported SASS placeholders. Empty input and partial failure return nonzero. This suite checks recovery only.

With the CuLifter Python environment, CUDA 13.2 and LLVM on PATH, rebuild the 19 SDK binaries or four representative library entries as follows. Supply new output directories. Volvo used libcublas.so.13 from CUDA 13.2.1 (cuBLAS 13.4.0.1) and the CUDA 13 build of cuDNN 9.20.0.48. The library script records original PTX, assembler commands, tool versions and cubin hashes.

```bash
bash test/cuda_sdk/build_inputs.sh sdk /tmp/sdk132
bash test/cuda_sdk/run.sh /tmp/sdk132/cubins
bash test/cuda_sdk/build_inputs.sh libraries /tmp/libs132 /path/to/libcublas.so.13 /path/to/cudnn/lib
bash test/cuda_sdk/run.sh /tmp/libs132/cubins
```

Set `CUOBJDUMP`, `LLVM_AS`, `OPT` and `CUDA_SDK_RESULTS` to select the disassembler, verifier tools and result parent. Each `*.latest` file points to the directory containing the SASS, IR, bitcode and per-input log.
