# Dalkılıç capstone, final vision round, synthetic-image job (19-20 Dec 2026): paths, classes and shared helpers. See vision/README.md.
"""Shared constants and helpers for the synthetic-image job."""
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data" / "synth_v1"
BATCHES = ROOT / "batches"
OUT = ROOT / "out"
LAUNCHES = ROOT / "launches.csv"   # one row per packet: packet, state, effort, note (not in the repository)
MODEL, EFFORT = "gpt-6.3-astra", "high"      # the model that drove Codex's image tool; default reasoning effort
ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]
ELEMENT_TEXT = {
    "Wall": "a wall: a vertical surface",
    "Beam": "a beam: a horizontal support member",
    "Slab": "a slab: a floor or ceiling plate",
    "Column": "a column: a vertical support member",
}
LEVEL_TEXT = {
    "Low": "Hairline cracks, usually under 1 mm, with no concrete loss. Includes shrinkage and plaster cracks.",
    "Medium": "Open cracks around 1-5 mm, local spalling, rust stains or a little exposed reinforcement.",
    "High": "Cracks over 5 mm, displacement, diagonal or X-shaped shear cracks, crushing or buckled reinforcement.",
}


def tasks():
    return list(csv.DictReader(open(ROOT / "tasks.csv")))


def extra_tasks():
    p = ROOT / "tasks_replacement.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def all_tasks():
    return tasks() + extra_tasks()


def launches():
    """The packet list: which packets were run, their state (finished, cancelled, invalid ...), effort and procedure."""
    rows = list(csv.DictReader(open(LAUNCHES))) if LAUNCHES.exists() else []
    for r in rows:
        if not r.get("effort"):
            r["effort"] = EFFORT
    return rows
