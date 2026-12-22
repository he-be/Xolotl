#!/bin/bash
# serve.sh TAG: Xolotl one box, same serve settings / prompts as Maya s22/onebox.sh
S=/root/xolotl-1222/nc-bench; N=$1; cd /root/maya-1235
python3 - <<P
import json
c=json.load(open("/root/maya/route-trace/s22/ob.json"))
c["_"]="Xolotl 1 box test 2026-12-22"; c["exe"]="/root/xolotl-1222/build-m5/src/mistral5_hf/xolotl-mistral-hf"; c["cwd"]="/root/xolotl-1222"; c["log"]="$S/$N.log"; c["port"]=8098
c["args"]=["--model","/root/models/nemochonk-flash-IQ2_XXS-mag-q8_0","--ctx","131072","--gpu-ids","1,0","--split","${SPLIT:-24}","--chunk","${CHUNK:-0}","--cuda-graph","1","--promote","8","--expert-profile","off",
 "--mtp","1","--mtp-gguf","/root/models/nemochonk-flash-MXFP4-q8_0/mtp/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf"]
c["env"]={"CUDA_DEVICE_ORDER":"PCI_BUS_ID","STRATA_NC_RAM_REGISTER":"1","STRATA_PCIE_COLD_PREFILL":"1","STRATA_NC_COLD_STREAM_PCT":"${PCT:-50}","STRATA_NC_COLD_HELPER":"1"}
c.pop("gpu",None)
json.dump(c,open("$S/$N.json","w"),indent=1)
P
: > $S/$N.log
setsid /root/maya/.venv/bin/python serve/server.py --engine maya --config $S/$N.json --port 8098 --host 127.0.0.1 > $S/$N.srv 2>&1 &
P=$!; echo "server pid $P"
for i in $(seq 1 300); do grep -q -e "^ready:" -e rror $S/$N.srv && break; sleep 1; done
tail -3 $S/$N.srv | cut -c1-300
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
python3 /root/maya/tools/nemochonk/split/pp_serve.py http://127.0.0.1:8098/v1 /root/maya/PPTEXT.txt
[ -n "$NODRIVE" ] || python3 /root/maya/route-trace/drive.py $S/prompts4.json 8098 > $S/$N.drive 2>&1
[ -n "$NODRIVE" ] && { kill -TERM $P; while kill -0 $P 2>/dev/null; do sleep 0.5; done; }
echo SVDONE
