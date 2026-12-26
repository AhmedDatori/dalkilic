#!/bin/bash
# Colab: calibrate the crack gate for a scene and run the two-stage component test.
#   bash fit_gate.sh SCENE_DIR NAME
# fit set: team TRAINING photos on the scene's walls (3 placements), test set: the held-out panels in anchors.json.
set -x
S=$1; N=$2
cd /content/capstone/testbed
for seed in 11 12 13; do
  [ -f $S/anchors_fit_${seed}_raw.json ] && continue
  python ${PLACER:-place_panels.py} $S /content/pack --set fit --count 128 --seed $seed --name anchors_fit_$seed.json ${PLACER_ARGS}
  python validate_panels.py $S anchors_fit_$seed.json
done
python - "$S" <<'PY'
import json, sys, pathlib
s = pathlib.Path(sys.argv[1]); out = []
for seed in (11, 12, 13):
    out += json.loads((s / f'anchors_fit_{seed}.json').read_text())
(s / 'anchors_fitall.json').write_text(json.dumps(out)); print('fit panels', len(out))
PY
python render_views.py $S $S/anchors_fitall.json ${N}_fit --per-panel 2 --seed 0 --roam 150 --zoomneg 150
python render_views.py $S $S/anchors.json ${N}_test --per-panel 2 --seed 1 --roam 80 --zoomneg 80
cd /content/capstone
export EQ_V3_DIR=/content/models/crack_v3
rclone copyto "gdrive:Projects/Crack Robot Test Bench/models/crack_e3/scene_gate.npz" /content/models/crack_e3/scene_gate.npz   # the deployed (Unreal-fitted) gate
python tools/eval_ptz.py --test ${N}_test --out /content/runs/${N}_ptz_before.json > /content/logs/ptz_before.txt 2>&1
python tools/eval_ptz.py --fit ${N}_fit --test ${N}_test --out /content/runs/${N}_ptz_after.json > /content/logs/ptz_after.txt 2>&1
cp /content/models/crack_e3/scene_gate.npz $S/scene_gate.npz
tail -40 /content/logs/ptz_after.txt
echo FIT_GATE_DONE
