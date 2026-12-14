# Consolidated project structure

`Crossy Road github` is the development project. The original `Crossy Road`
folder remains untouched as a backup.

```text
Crossy Road github/
  src/                         Current application code
    agent/                     DQN model and reinforcement learning loop
    capture/                   Emulator window detection and capture
    control/                   ADB controls
    environment/               Game environment and rewards
    perception/                YOLO detector and state extraction
    run/                       Play and detection entry points
  data.yaml                    YOLO dataset configuration, including test split
  dataset/
    images/train/              112 training images
    images/val/                14 validation images
    images/test/               14 held-out test images
    images/unlabeled/          90 original unlabeled images
    labels/train/              112 matching training label files
    labels/val/                14 matching validation label files
    labels/test/               14 matching test label files
    split_manifest.json       Seed 42 assignment of all 140 labeled images
    auto_labels/               Existing first auto-labeling output
    auto_labels_v2/            Second auto-labeling output
    archives/oldDataset.zip    Original dataset archive
  models/
    crossy_yolo.pt             Current detector; original train7 best.pt
    crossy_dqn3.pt             Current agent; original finalCodes checkpoint
    pretrained/yolov8n.pt      Original base YOLO model
    archive/early/             Earlier checkpoints from the original models/
    archive/finalCodes/        Other checkpoints from finalCodes/models/
  scripts/yolo/                Original training, labeling, and inspection scripts
  experiments/yolo/runs/       All original training and prediction outputs
  docs/
    reports/                   Original phase reports (DOCX and PDF)
    PROJECT_STRUCTURE.md       This guide
    migration-manifest.json    Original-to-new paths, sizes, and SHA-256 hashes
  archive/
    legacy/finalCodes/         Four older code files that differ from src/
    manual_control/            Original keyboard and screen capture experiments
  ReadMe.md
  requirements.txt
```

## What was preserved

891 files were copied and 187 source files were already present at their mapped
destinations: 1,078 original files are accounted for. Every mapped destination
was checked against its original using SHA-256. The copy added approximately
437.49 MiB. The original source files were checked again after copying.

All 194 pre-existing project files were preserved during the copy. Afterwards,
the README was extended to link this guide and explain the current status.
Existing application code, dependencies, and current model files were not
changed.

The local `.venv`, Python `__pycache__` directories, and four YOLO `.cache` files
were excluded because they are generated locally. Their locations are recorded
in the manifest. Empty experiment output directories were also recreated; Git
does not track empty directories.

## How original paths map to this project

| Original location | Consolidated location |
| --- | --- |
| `dataset/images/`, `dataset/labels/` | Same paths under `dataset/` |
| `dataset/labels_auto/auto_labels/` | `dataset/auto_labels/` (already present) |
| `dataset/labels_auto2/auto_labels/` | `dataset/auto_labels_v2/` |
| `oldDataset.zip` | `dataset/archives/oldDataset.zip` |
| `data.yaml` | `data.yaml` |
| `yolov8n.pt` | `models/pretrained/yolov8n.pt` |
| `models/` | `models/archive/early/` |
| `finalCodes/models/crossy_dqn3.pt` | `models/crossy_dqn3.pt` (already present) |
| Other `finalCodes/models/` files | `models/archive/finalCodes/` |
| `runs/` | `experiments/yolo/runs/` |
| `Phases/` | `docs/reports/` |
| YOLO scripts at the original root | `scripts/yolo/` |
| `actionSpace.py`, `screenCaptue.py`, `test2.py`, `windowDetection.py` | `archive/manual_control/` |
| Unchanged `finalCodes/*.py` files | Their existing locations in `src/` |
| Differing `finalCodes/*.py` files | `archive/legacy/finalCodes/` |

The preserved older versions are `environment.py`, `train_rl.py`, `play_ai.py`,
and `test.py`. The per-file manifest is the authoritative mapping.

## Script reference

| Script in `scripts/yolo/` | Original purpose |
| --- | --- |
| `train_yolo.py` | Train the base detector |
| `fine_tune_check.py` | Fine-tune and inspect predictions |
| `autoLapel.py` | Generate automatic labels |
| `checkTrain.py` | Display training images with label boxes |
| `check_predictions.py` | Inspect validation predictions |
| `showAccur.py` | Evaluate a detector |
| `test3.py` | Inspect a single-image prediction |

## Current limitations and next work

Update: the current application under `src/` has since been improved. See
[the v2 training guide](TRAINING.md) for fixed imports, temporal observations,
movement verification, rewards, and Double DQN. The notes below record the
state at consolidation; imported historical scripts still retain their old paths.

This was a content-preserving consolidation. Original scripts and historical
experiment configurations retain their original contents, including old local
paths. The scripts in `scripts/yolo/` need path updates for the locations above
before use. Auto-labeling outputs are preserved separately from the original
unlabeled images; do not assume generated preview images are raw training inputs.

The current `src/` application still needs the fixes identified during review:

- Complete the package imports and correct the documented launch commands.
- Use a consistent player class ID: the dataset defines player as `2`, but
  death detection currently checks `0` (car).
- Make state extraction independent of detection ordering.
- Make dataset, model, emulator, and screen coordinates configurable.
- Verify the integrated project with the emulator before further training.

The manifest verifies transferred file contents. Syntax checks do not establish
that the application or the historical scripts run correctly with the emulator.
