#!/bin/bash
# kl.sh TAG [engine args...]: the 5 KL texts of /root/maya/kl/chk through xolotl-mistral-hf, against llama.cpp MXFP4 and Maya IQ2_XXS
cd /root/xolotl-1222/nc-bench; T=$1; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID; C=/root/maya/kl/chk
PY=/root/llama.cpp-nc/.venv-convert/bin/python; K=/root/maya/tools/nemochonk/split/kl_compare.py
$PY - <<P
import struct
with open("kl5.rows","wb") as f:
    for x in ("code-c0","code-c1","code-c2","ja-c0","ja-c1"):
        r=[int(v) for v in open("$C/my-"+x+".ids").read().split(",")]; f.write(struct.pack("<%di"%(len(r)+1),len(r),*r))
P
rm -f $T.lg
${BIN:-../build-m5/src/mistral5_hf/xolotl-mistral-hf} --model /root/models/nemochonk-flash-IQ2_XXS-mag-q8_0 --ctx 4096 --gen 0 --ids-file kl5.rows --logits-dump $T.lg --logits-stride 1 "$@" > $T.log 2>&1
echo "exit $?"; cut -c1-300 $T.log | tail -${TAIL:-25}
$PY - <<P
import struct
n=262144*4*512
with open("$T.lg","rb") as f:
    for x in ("code-c0","code-c1","code-c2","ja-c0","ja-c1"):
        b=f.read(n); assert len(b)==n,(x,len(b)); open("$T-"+x+".bin","wb").write(struct.pack("<II",262144,0)+b)
P
rm -f $T.lg
echo CODE; $PY $K cmp $C/ll-code.bin $T-code-c{0,1,2}.bin; echo JA; $PY $K cmp $C/ll-ja.bin $T-ja-c{0,1}.bin
$PY - <<P
import numpy as np
for x in ("code-c0","ja-c0"):
    a,b=[np.fromfile(p,dtype=np.float32,offset=8,count=262144*512).reshape(512,-1)[256:].astype(np.float64) for p in ("$C/iq2-"+x+".bin","$T-"+x+".bin")]
    ls=lambda z:(z-z.max(-1,keepdims=True))-np.log(np.exp(z-z.max(-1,keepdims=True)).sum(-1,keepdims=True))
    a,b=ls(a),ls(b); k=(np.exp(a)*(a-b)).sum(-1); print(x,"KL(maya-iq2||xolotl) mean %.5f median %.5f max %.4f top1 %.2f%%"%(k.mean(),np.median(k),k.max(),100*(a.argmax(-1)==b.argmax(-1)).mean()))
P
