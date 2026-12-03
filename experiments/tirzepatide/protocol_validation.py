#!/usr/bin/env python3
"""Validation-set evaluation of every learner; extends protocol_shared_reward.py."""
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_shared_reward as r11  # noqa: E402

rre, rcr, cp = r11.rre, r11.rcr, r11.cp
CHANNELS = json.loads((HERE / "data_manifest.json").read_text())["aux_input"]
