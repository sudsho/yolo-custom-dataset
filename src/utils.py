"""small helpers shared by data_prep / train / predict."""
import os
import yaml
from pathlib import Path


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def project_root():
    # src/utils.py -> src -> repo root
    return Path(__file__).resolve().parent.parent


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
