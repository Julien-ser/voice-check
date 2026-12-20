"""Build ../calibration.json from the authors' published per-clip scores and the public labels.

    uv run --with pyarrow --with numpy eval/build_calibration.py <dir for downloads>

Each benchmark counts equally, and real and fake count equally within each one. So the percentage answers
"of benchmark clips scoring like this, how many were fake?", NOT "what is the chance YOUR clip is fake?".
Scores are the 32-window means; the site averages fewer windows, which the authors show changes EER very little.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REV = "6384969251dd481728f815aff38bc26b76b4a545"
SETS = ["InTheWild", "SONAR", "DeepVoice", "ASVspoof5", "VoiceWukong_Std"]
EDGES = [-7, -6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3]
BANDS = {"fake": 90, "real": 10}


def fetch(url, path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def load(d, tmp):
    labels = pq.read_table(fetch(f"https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/{d}/resolve/main/data/labels.parquet", tmp / f"l_{d}.parquet")).to_pylist()
    lines = fetch(f"https://huggingface.co/lab260/AASIST4/resolve/{REV}/evaluation/multisegment/{d}/scores.txt", tmp / f"s_{d}.txt").read_text().splitlines()
    scores = {k: float(v) for k, v in (x.rsplit(maxsplit=1) for x in lines)}
    return np.array([scores[r["utterance_id"]] for r in labels]), np.array([r["label"] == 1 for r in labels])


def hist(x):
    return np.bincount(np.searchsorted(EDGES, x, side="right"), minlength=len(EDGES) + 1) / len(x)


def isotonic(p, w):
    """Pool adjacent violators so the percentage never rises as the score gets more 'real'."""
    blocks = []
    for pi, wi in zip(p, w):
        blocks.append([pi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            a, b = blocks[-2], blocks.pop()
            blocks[-1] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
    return [b[0] for b in blocks for _ in range(b[2])]


def main():
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    data = {d: load(d, tmp) for d in SETS}
    fake = np.mean([hist(x[y]) for x, y in data.values()], axis=0)
    real = np.mean([hist(x[~y]) for x, y in data.values()], axis=0)
    pct = np.array(isotonic(100 * fake / (fake + real), fake + real))
    f, r = pct >= BANDS["fake"], pct <= BANDS["real"]
    per_set = {}
    for d, (x, y) in data.items():
        b = np.searchsorted(EDGES, x, side="right")
        per_set[d] = {"clips": len(x),
                      "real_called_fake_pct": round(100 * f[b[~y]].mean(), 2), "real_unsure_pct": round(100 * (~f & ~r)[b[~y]].mean(), 2),
                      "fake_called_real_pct": round(100 * r[b[y]].mean(), 2), "fake_unsure_pct": round(100 * (~f & ~r)[b[y]].mean(), 2)}
    out = {"model_revision": REV, "edges": EDGES, "fake_pct": [round(p, 1) for p in pct], "bands": BANDS, "per_benchmark": per_set}
    (Path(__file__).parent.parent / "calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
