source $REMOTE_ROOT/papers/B5/env.sh
for i in 1 2 3 4 5 6 7 8 9 10; do curl -sSL -C - --retry 5 --speed-time 60 --speed-limit 10000 -o $REMOTE_ROOT/papers/B5/models/PIGuard/model.safetensors https://hf-mirror.com/leolee99/PIGuard/resolve/main/model.safetensors && break; echo retry $i; done; echo PIG_DONE $(stat -c %s $REMOTE_ROOT/papers/B5/models/PIGuard/model.safetensors)
