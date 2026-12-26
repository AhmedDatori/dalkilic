#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: reproduction check of the phase 7 study run with p10_train.py. See vision/README.md.
"""Phase 10, stage 0: the new training script with default options must repeat phase 7's run real__lr3e-05__r0.
usage: python3 p10_repro_check.py P7_RUN_PREFIX P10_RUN_PREFIX"""
import json
import sys
import numpy as np
a, b = sys.argv[1:3]
ja, jb = json.load(open(a + ".json")), json.load(open(b + ".json"))
za, zb = np.load(a + ".npz"), np.load(b + ".npz")
print("train ids equal:", list(za["train_ids"]) == list(zb["train_ids"]), len(zb["train_ids"]))
for k in ("rv", "rt"):
    print(k, "ids equal:", list(za[f"{k}_ids"]) == list(zb[f"{k}_ids"]))
    for h in ("element", "damage"):
        d = np.abs(za[f"{k}_{h}"].astype(np.float32) - zb[f"{k}_{h}"].astype(np.float32)).max()
        print(f"  {h}: largest probability difference over all 15 epochs {d:.6f}")
for ha, hb in zip(ja["history"], jb["history"]):
    same = (ha["train_loss"] == hb["train_loss"] and ha["rv_element_f1"] == hb["rv_element_f1"] and ha["rv_damage_f1"] == hb["rv_damage_f1"])
    print(ha["epoch"], ha["train_loss"], hb["train_loss"], ha["rv_element_f1"], hb["rv_element_f1"], ha["rv_damage_f1"], hb["rv_damage_f1"], "same" if same else "DIFFERENT")
