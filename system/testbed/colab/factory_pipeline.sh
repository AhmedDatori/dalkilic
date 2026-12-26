#!/bin/bash
# Colab: abandoned factory scene (Wikimedia Commons drone videos, CC BY 3.0, "Drozwik Drones") end to end.
set -x
S=/content/scenes/factory
for i in $(seq 1 720); do grep -q SFM_DONE /content/logs/sfm_factory.log && break; sleep 30; done
grep SFM_DONE /content/logs/sfm_factory.log || { echo SFM_FAILED; exit 1; }
bash /content/tb/train_splat_default.sh $S 30000
cd /content/capstone/testbed
python build_scene_splat.py $S/train_default/ckpts/ckpt_29999_rank0.pt $S/colmap $S/bench \
  --name "Abandoned Goodyear factory, Bowmanville (drone video)" \
  --credit "Drozwik Drones, Wikimedia Commons: Abandoned Goodyear Factory (Urban Exploring) - Bowmanville, Ontario, Canada (01-03)" \
  --licence "CC BY 3.0" --source "https://commons.wikimedia.org/wiki/File:Abandoned_Goodyear_Factory_(Urban_Exploring)_-_Bowmanville,_Ontario,_Canada_(01).webm"
python place_panels.py $S/bench /content/pack --set test --count 227 --seed 1
python validate_panels.py $S/bench anchors.json
bash /content/tb/fit_gate.sh $S/bench factory
echo FACTORY_DONE
