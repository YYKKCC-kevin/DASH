#!/usr/bin/env python3
"""Entry point for the main analysis, the comparators and the sensitivity analyses S1 and S2.

python run.py --job r26 --run A  --out-root results_main                                         run A
python run.py --job r27 --run main --out-root results_main/r27 --ref-a results_main/A            comparators
python run.py --job r26 --run S1 --out-root results_main                                         S1 (likewise S2)
--seeds restricts the partitions (default 40-69).  The analysis data are restricted; see data/README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_state22 as r17  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def data_sources():
    s = json.loads((HERE / "data_manifest.json").read_text())["analysis"]
    return {"r29": (r17.rre.REPO / s["output"], s["output_sha256"])}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--data", default="r29", choices=["r29"])
    ap.add_argument("--job", required=True, choices=["r26", "r27"])
    a, rest = ap.parse_known_args()
    assert "--out-root" in rest, "an explicit --out-root is required"
    out = Path(rest[rest.index("--out-root") + 1]).resolve()
    path, digest = data_sources()[a.data]
    assert sha(path) == digest, f"unexpected input {path}"
    r17.DATA17, r17.DATA17_SHA = path, digest
    orig_build, calls = r17.r13.build, []

    def build_checked(cell, *args, **kw):          # C22b: the INT source at every load is the chosen input
        src = r17.r13.SOURCES["INT"]
        assert (Path(src[0]), src[1]) == (path, digest), f"INT source {src} is not the chosen input"
        calls.append(cell)
        return orig_build(cell, *args, **kw)
    r17.r13.build = build_checked
    import main_runs  # noqa: E402
    import comparator_runs  # noqa: E402
    mod = main_runs if a.job == "r26" else comparator_runs
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"data": a.data, "input": str(path), "input_sha256": digest,
           "job": a.job, "argv": rest, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "code": {p.name: sha(p) for p in [Path(__file__), HERE / "main_runs.py", HERE / "comparator_runs.py",
                                             HERE / "protocol_state22.py", HERE / "protocol_aux.py"]}}
    run = rest[rest.index("--run") + 1] if "--run" in rest else "na"
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (out / f"r29_config_{a.job}_{run}_{stamp}.json").write_text(json.dumps(cfg, indent=1))
    sys.argv = [mod.__file__, *rest]
    mod.main()
    assert calls, "protocol_aux.build was never called through the check"
    cfg.update(build_calls=calls, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / f"r29_config_{a.job}_{run}_{stamp}.json").write_text(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
