import sys, time
from huggingface_hub import snapshot_download
for m in ["microsoft/deberta-v3-base","leolee99/PIGuard"]:
    print("==", m, time.ctime(), flush=True)
    try:
        p = snapshot_download(m, ignore_patterns=["*.pth","*.onnx","onnx/*","*.msgpack","*.h5","*.ot","*.bin"] if m!="leolee99/PIGuard" else ["*.onnx","onnx/*","*.msgpack","*.h5","*.ot"])
        print("OK", p, flush=True)
    except Exception as e:
        print("FAIL", m, repr(e)[:400], flush=True)
print("DL2_DONE", time.ctime(), flush=True)
