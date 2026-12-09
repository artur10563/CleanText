"""Запуск ноутбука розроблення на Kaggle через командний рядок.
Використання (після створення акаунта Kaggle з підтвердженим телефоном і токена API):
  py colab/v4/kaggle_run.py push <kaggle_username> [dev|confirm_main|confirm_detect|control256|annot_distil|annot_ukr]    – завантажити й запустити ноутбук у фоні (GPU, Internet)
  py colab/v4/kaggle_run.py status <kaggle_username> [назва]    – стан виконання
  py colab/v4/kaggle_run.py output <kaggle_username> [назва]    – результати в tests/results/v4_<назва>_kaggle/
Токен API (access_token) лежить у ~/.kaggle/ і нікуди не передається, окрім сервера Kaggle.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOKS = {"dev": "UA_Label_Noise_v4_dev.ipynb", "confirm_main": "UA_Label_Noise_v4_confirm_main.ipynb",
             "confirm_detect": "UA_Label_Noise_v4_confirm_detect.ipynb", "control256": "UA_Label_Noise_v4_control256.ipynb",
             "annot_distil": "UA_Label_Noise_v4_annot_distil.ipynb", "annot_ukr": "UA_Label_Noise_v4_annot_ukr.ipynb",
             "stable_alt": "UA_Label_Noise_Stable_Alternative_kaggle.ipynb"}
STAGE_ROOT = HERE / "_kaggle_stage"


def kg(*args):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True, encoding="utf-8")
    print((r.stdout + r.stderr).strip())
    return r.returncode


def main():
    if len(sys.argv) < 3:
        print(__doc__); return 1
    cmd, user = sys.argv[1], sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else "dev"
    nbfile = HERE / NOTEBOOKS[name]
    slug = "ua-label-noise-v4-" + name.replace("_", "-")
    if name == "dev":
        slug = "ua-label-noise-v4-dev"
    ref = f"{user}/{slug}"
    if cmd == "push":
        stage = STAGE_ROOT / name
        stage.mkdir(parents=True, exist_ok=True)
        shutil.copy(nbfile, stage / nbfile.name)
        meta = {"id": ref, "title": slug.replace("-", " "), "code_file": nbfile.name, "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
        (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return kg("kernels", "push", "-p", str(stage), "--accelerator", "NvidiaTeslaT4")
    if cmd == "status":
        return kg("kernels", "status", ref)
    if cmd == "output":
        out = HERE.parent.parent / "tests" / "results" / f"v4_{name}_kaggle"
        out.mkdir(parents=True, exist_ok=True)
        return kg("kernels", "output", ref, "-p", str(out))
    print(__doc__); return 1


if __name__ == "__main__":
    sys.exit(main())
