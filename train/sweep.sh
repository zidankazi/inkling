#!/bin/sh
# trains each candidate size for the same number of steps, one after another
# usage: sh train/sweep.sh [steps]
cd "$(dirname "$0")"
steps=${1:-3000}
for cfg in "32 2048" "32 1024" "32 512" "24 1024" "16 1024" "16 512"; do
  set -- $cfg
  tag="sweep/d$1-b$2"
  echo "== $tag"
  uv run train.py --dim "$1" --buckets "$2" --steps "$steps" --tag "$tag" > "../build/$tag.log" 2>&1
  grep -E "^params|^(test|unseen):" "../build/$tag.log"
done
