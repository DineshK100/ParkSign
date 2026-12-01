#!/bin/bash
# E1 on the real sign photos: cropped signs, then the full photos (qwen2.5vl:3b via Ollama).
cd "$(dirname "$0")/.."
source setup.sh >/dev/null 2>&1
for d in signs signs_full; do
  echo "===== $d"
  python -m signpark_perception.eval_signs --dir src/signpark_gazebo/$d --backends ollama --out results/e1_real_$d.csv
done
echo "E1 DONE"
