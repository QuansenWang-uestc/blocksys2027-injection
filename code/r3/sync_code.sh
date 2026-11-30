#!/bin/sh
# push main code to mus1 without touching helper-agent folders (they sync their own) and never overwriting newer remote files
cd . && rsync -a --update --exclude __pycache__ --exclude '.pydeps*' \
  --exclude 'r3/e2e/' --exclude 'r3/text/' --exclude 'r3/attn/' code/ mus1:$REMOTE_ROOT/papers/B5/code/
