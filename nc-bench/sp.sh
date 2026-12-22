#!/bin/bash
# sp.sh TAG D2|C1v [engine args]: fixed-text decode (steps of 4), MTP head loaded, 128k KV, no expert profile - as Maya s iq2.sh
cd /root/xolotl-1222/nc-bench; T=$1; X=$2; shift 2; F=/root/xolotl-1222/nc-bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MD=/root/models/nemochonk-flash-IQ2_XXS-mag-q8_0; MT=/root/models/nemochonk-flash-MXFP4-q8_0/mtp/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf
nvidia-smi dmon -s pucvmet -d 5 -c 200 > $T.dmon 2>/dev/null & DM=$!
${BIN:-../build-m5/src/mistral5_hf/xolotl-mistral-hf} --model $MD --mtp-gguf $MT --ctx ${CTX:-131072} --expert-profile ${PROF:-off} --gen 0 --ids "$(cat $F/$X.prompt.csv)" --force-ids $F/$X.force.csv "$@" > $T.log 2>&1
echo "$T exit $?"; kill $DM 2>/dev/null; grep -a -E "\[nc\]|ERR" $T.log | cut -c1-330
