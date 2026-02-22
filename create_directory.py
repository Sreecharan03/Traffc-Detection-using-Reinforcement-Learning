# =============================================================
# FILE: create_directory.py
# PURPOSE: Creates the full project directory structure
# RUN THIS FIRST before any other file!
# HOW TO RUN: python create_directory.py
# =============================================================

import os

# ─────────────────────────────────────────
# BASE: Studio root (your working directory)
# ─────────────────────────────────────────

BASE = "/teamspace/studios/this_studio"

# ─────────────────────────────────────────
# ALL FOLDERS TO CREATE
# ─────────────────────────────────────────

folders = [
    "src",           # all python module files
    "notebooks",     # YOLO training + DRL training notebooks
    "models",        # saved model files (.pt, .pth)
    "data/videos",   # raw traffic video files
    "data/dataset",  # YOLO labeled dataset (images + labels)
    "sumo_config",   # SUMO road network + route files
    "results",       # evaluation graphs + comparison outputs
]

# ─────────────────────────────────────────
# CREATE FOLDERS + README per folder
# ─────────────────────────────────────────

print("\n" + "="*50)
print("  Creating Project Directory Structure")
print("="*50)

for folder in folders:
    full_path = os.path.join(BASE, folder)
    os.makedirs(full_path, exist_ok=True)
    print(f"  [OK] {full_path}")

# ─────────────────────────────────────────
# CREATE EMPTY PLACEHOLDER FILES
# So folders are visible and purpose is clear
# ─────────────────────────────────────────

placeholders = {
    "src/__init__.py":             "# src package init",
    "models/.gitkeep":             "# place bestt.pt and drl_agent.pth here",
    "data/videos/.gitkeep":        "# place your traffic video files here",
    "data/dataset/.gitkeep":       "# place YOLO labeled dataset here",
    "sumo_config/.gitkeep":        "# place .net.xml .rou.xml .sumocfg here",
    "results/.gitkeep":            "# evaluation graphs will be saved here",
}

for rel_path, content in placeholders.items():
    full_path = os.path.join(BASE, rel_path)
    with open(full_path, "w") as f:
        f.write(content + "\n")
    print(f"  [OK] {full_path}")

# ─────────────────────────────────────────
# FINAL STRUCTURE PRINT
# ─────────────────────────────────────────

print("\n" + "="*50)
print("  Final Project Structure:")
print("="*50)

structure = """
/teamspace/studios/this_studio/
    │
    ├── bestt.pt                  ← your existing YOLO model (already here)
    │
    ├── src/                      ← all python source files
    │   ├── __init__.py
    │   ├── video_analytics.py    ← Phase 3 (DONE)
    │   ├── environment.py        ← Phase 4 (next)
    │   ├── signal_controller.py  ← Phase 6
    │   └── evaluate.py           ← Phase 7
    │
    ├── notebooks/                ← ML training notebooks only
    │   ├── 01_yolo_training.ipynb
    │   └── 02_drl_training.ipynb
    │
    ├── models/                   ← saved model weights
    │   ├── bestt.pt              ← copy/symlink your model here too
    │   └── drl_agent.pth         ← DRL model saved after training
    │
    ├── data/
    │   ├── videos/               ← put your traffic .mp4 files here
    │   └── dataset/              ← YOLO dataset (images + labels)
    │
    ├── sumo_config/              ← SUMO simulation config files
    │   ├── network.net.xml
    │   ├── routes.rou.xml
    │   └── simulation.sumocfg
    │
    ├── results/                  ← graphs, comparison tables saved here
    │
    └── main.py                   ← final entry point (Phase 6)
"""

print(structure)
print("="*50)
print("  Directory setup COMPLETE!")
print("  Next step: place video_analytics.py inside src/")
print("="*50)