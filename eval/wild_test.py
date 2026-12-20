"""Score labelled clips as they are, and again after voice-note and phone-call compression.

    python eval/wild_test.py <manifest.json> <out.json>      manifest: [{"path","set","id","fake","system"}]
"""
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import SR, BadAudio, Calibration, Detector, decode  # noqa: E402

VARIANTS = {"original": None,
            "voice note (Opus 16 kbps)": ("ogg", ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"]),
            "phone call (AMR 12.2 kbps)": ("amr", ["-c:a", "libopencore_amrnb", "-ar", "8000", "-b:a", "12.2k"])}


def main():
    clips, out = json.loads(Path(sys.argv[1]).read_text()), []
    det, cal = Detector(Path.home() / ".local/share/paper-to-product/aasist4"), Calibration()
    with tempfile.TemporaryDirectory() as tmp:
        for name, enc in VARIANTS.items():
            for c in clips:
                path = c["path"]
                if enc:
                    path = f"{tmp}/x.{enc[0]}"
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", c["path"], "-ac", "1", *enc[1], path], check=True)
                try:
                    y = decode(path)
                except BadAudio:
                    out.append({**c, "variant": name, "verdict": "refused"})
                    continue
                t = time.monotonic()
                score = det.score(y)
                out.append({**c, "variant": name, "score": score, "verdict": cal(score)[0],
                            "seconds": len(y) / SR, "compute_s": time.monotonic() - t})
            groups = defaultdict(Counter)
            for r in out:
                if r["variant"] == name:
                    groups[(r["set"], r["system"] or ("fake" if r["fake"] else "real"), r["fake"])][r["verdict"]] += 1
            for k, v in sorted(groups.items()):
                print(name, k, dict(v), flush=True)
            Path(sys.argv[2]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
