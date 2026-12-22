#!/bin/bash
# build-m5.sh - the Mistral 5 engine (src/mistral5_hf) for the 3090 (sm_86) + V100 (sm_70)
set -e
cd /root/xolotl-1222
[ -f build-m5/build.ninja ] || cmake -S . -B build-m5 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;70" -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ENABLE_CUDA=ON -DXOLOTL_BUILD_MISTRAL_HF=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DSTRATA_GGML_DIR=/root/xolotl-1222/third_party/llama.cpp
cmake --build build-m5 -j 8 --target xolotl-mistral-hf xolotl-mistral-hf-test
echo M5-OK $(date)
