#!/bin/bash
# build1219.sh - upstream 9df7e908 merged into llm-server-1219; options of build1215.sh + the 4 fused ops
set -e
cd /root/xolotl-1219
[ -d third_party/llama.cpp ] || cp -a /root/xolotl-split/third_party/llama.cpp third_party/llama.cpp
bash tools/xolotl/fetch-llama.sh
cmake -S . -B build-xolotl-1219 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;70" -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_DENSE=ON -DSTRATA_DSV41_COPIES_OP=ON -DSTRATA_DSV41_ROUTE_OP=ON -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DSTRATA_GGML_DIR=/root/xolotl-1219/third_party/llama.cpp
nice -n 10 cmake --build build-xolotl-1219 -j 12 --target ds41_generate ds41_helper test_ds41_moe_gpu iq_multi_parity test_ds41_exl3_coop
echo BUILD-OK $(date)
