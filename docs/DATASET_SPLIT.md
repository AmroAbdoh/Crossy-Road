# Labeled dataset split

The 140 labeled screenshot and annotation pairs are assigned by a reproducible
shuffle with Python random seed 42:

| Split | Images | Share |
| --- | ---: | ---: |
| Training | 112 | 80% |
| Validation | 14 | 10% |
| Test | 14 | 10% |

`dataset/split_manifest.json` records every filename and the seed. Image files
and matching YOLO label files were moved together; no labeled pair was discarded.
The original detector checkpoint and reinforcement-learning checkpoints were
not modified. `data.yaml` now defines all three splits.

This is a random image-level split, as requested. If screenshots from one
continuous gameplay recording are near-duplicates, random assignment can place
related frames in different splits and make evaluation optimistic. The test
subset has no `train_light_on` instance because the entire dataset contains only
two such annotations. With 14 test images, metrics are preliminary and should
not be treated as a precise estimate of general performance.
