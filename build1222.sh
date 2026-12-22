#!/bin/bash
# build1222.sh - upstream a9452cc0 merged into llm-server-1222; options of build1219.sh + the Mistral 5 engine (src/mistral5_hf)
set -e
cd /root/xolotl-1222
[ -d third_party/llama.cpp ] || cp -a /root/xolotl-1219/third_party/llama.cpp third_party/llama.cpp
bash tools/xolotl/fetch-llama.sh
cmake -S . -B build-xolotl-1222 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;70" -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_DENSE=ON -DSTRATA_DSV41_COPIES_OP=ON -DSTRATA_DSV41_ROUTE_OP=ON -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON -DXOLOTL_BUILD_MISTRAL_HF=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DSTRATA_GGML_DIR=/root/xolotl-1222/third_party/llama.cpp
nice -n 10 cmake --build build-xolotl-1222 -j 12 --target ds41_generate ds41_helper test_ds41_moe_gpu iq_multi_parity test_ds41_exl3_coop test_ds41_dense
echo BUILD-OK $(date)
