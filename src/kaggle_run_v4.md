# Kaggle GPU Guide — V4 (Restormer + Physics-Matched 128×128 + Notch/Prefill + FFL + D4 Ensemble)

**IMPORTANT:** On Kaggle, create a **NEW** GPU notebook (`T4 x2` or `P100`) with **ONLY** these two inputs attached:
1. `vlg-pixel-play-27` (competition data)
2. Your new `v4_restormer.zip` dataset

Paste this single cell and click **Save Version → Save & Run All (Commit)**:

```python
import os, shutil, subprocess, zipfile
from pathlib import Path

work = Path("/kaggle/working/pixelplay_v4")
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)

zips = list(Path("/kaggle/input").rglob("v4_restormer.zip"))
if zips:
    with zipfile.ZipFile(zips[0], "r") as zf:
        zf.extractall(work)
else:
    markers = [p for p in Path("/kaggle/input").rglob("predict_v4.py")]
    assert markers, "Could not find v4_restormer.zip or predict_v4.py in /kaggle/input"
    shutil.copytree(markers[0].parent, work, dirs_exist_ok=True)

for req in ("train.py", "predict_v4.py", "restormer_arch.py", "synth.py", "dataset.py", "weights/real_denoising.pth", "checkpoints/v1_best.pt"):
    assert (work / req).is_file(), f"Missing {req} in {work}"

stage2_dirs = [p for p in Path("/kaggle/input").rglob("stage2") if p.is_dir() and p.parent.name == "train"]
assert stage2_dirs, "Could not find competition dataset under /kaggle/input"
os.environ["DATA_DIR"] = str(stage2_dirs[0].parents[1])
print("DATA_DIR =", os.environ["DATA_DIR"])

os.chdir(work)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run(["pip", "install", "-q", "opencv-python-headless", "scipy", "pillow"], check=True)
subprocess.run(["python", "-u", "train.py", "--epochs", "40", "--batch_size", "8"], check=True)
subprocess.run(["python", "-u", "predict_v4.py", "--batch_size", "8"], check=True)

shutil.copy(work / "checkpoints" / "best_restormer.pt", "/kaggle/working/best_restormer.pt")
shutil.copy(work / "submission_v4.csv", "/kaggle/working/submission_v4.csv")
shutil.copy(work / "logs" / "train_v4.csv", "/kaggle/working/train_v4.csv")
print("ALL DONE! Download submission_v4.csv, best_restormer.pt, and train_v4.csv from /kaggle/working/")
```
