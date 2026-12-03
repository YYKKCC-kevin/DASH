#!/usr/bin/env python3
"""Split preparation shared by the O-learning and behavior-cloning references."""
import hashlib
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olearning as r19  # noqa: E402

r18, r17, r13, r11, rcr = r19.r18, r19.r17, r19.r13, r19.r11, r19.rcr
ARM = "fair"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
