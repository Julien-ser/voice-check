"""AASIST4 scoring on CPU via ONNX Runtime (no torch).

Preprocessing follows the authors' onnx_inference.py / model.py (lab260ai/AASIST4, CC BY-NC 4.0):
16 kHz mono -> pre-emphasis 0.97 -> 64,600-sample windows (short audio looped)
-> SeamlessM4T log-mel features on the first 64,200 samples -> bona fide logit.
"""
import bisect
import json
import subprocess
from pathlib import Path

import numpy as np

SR, WINDOW, ENC = 16000, 64600, 64200
MIN_SECONDS, MAX_SECONDS = 1.0, 60
HERE = Path(__file__).parent
# Only plain audio/video containers. Playlist-style formats (hls, concat, ...) could make ffmpeg open other files.
FORMATS = "wav,mp3,ogg,flac,aac,amr,aiff,caf,matroska,webm,mov,mp4,m4a"


class BadAudio(ValueError):
    """The upload can't be scored; the message is shown to the user."""


def decode(path):
    """Decode any supported file to 16 kHz mono float32, keeping at most MAX_SECONDS."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS,
           "-i", f"file:{path}", "-map", "0:a:0", "-t", str(MAX_SECONDS), "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "pipe:1"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=20)
    except subprocess.TimeoutExpired:
        raise BadAudio("That file took too long to read. Try a shorter clip.")
    if p.returncode or not p.stdout:
        raise BadAudio("Couldn't read any audio in that file. Try an MP3, M4A, WAV or OGG.")
    y = np.frombuffer(p.stdout, np.float32)
    if len(y) < MIN_SECONDS * SR:
        raise BadAudio("That clip is under a second long. Use at least 4 seconds of speech.")
    if np.sqrt(np.mean(y ** 2)) < 1e-3:
        raise BadAudio("That clip is silent, or nearly. Check the recording and try again.")
    return y


def windows(y, limit):
    """Up to `limit` evenly spaced model windows covering the clip."""
    y = np.concatenate([y[:1], y[1:] - 0.97 * y[:-1]]).astype(np.float32)
    if len(y) <= WINDOW:
        return [np.tile(y, WINDOW // len(y) + 1)[:WINDOW]]
    n = min(limit, int(np.ceil((len(y) - WINDOW) / (WINDOW // 2))) + 1)
    if n == 1:
        return [y[:WINDOW]]
    return [y[s:s + WINDOW] for s in np.linspace(0, len(y) - WINDOW, n).astype(int)]


class Detector:
    def __init__(self, model_dir, max_windows=4, threads=0):
        import onnxruntime as ort
        from transformers import SeamlessM4TFeatureExtractor
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.fe = SeamlessM4TFeatureExtractor(
            **{k: v for k, v in cfg.items() if k not in ("feature_extractor_type", "processor_class")})
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_dir / "aasist4.onnx"), opts, providers=["CPUExecutionProvider"])
        self.max_windows = max_windows

    def score(self, y):
        """Mean bona fide logit over the windows. Higher = more likely a real voice."""
        out = []
        for w in windows(y, self.max_windows):  # one at a time keeps peak memory flat
            f = self.fe(raw_speech=[w[:ENC]], sampling_rate=SR, return_tensors="np")
            out.append(self.sess.run(None, {"input_features": f["input_features"].astype(np.float32),
                                            "attention_mask": f["attention_mask"].astype(np.int64)})[0][0, 1])
        return float(np.mean(out))


class Calibration:
    """Maps a logit to 'out of 100 benchmark clips scoring like this, how many were fake'."""

    def __init__(self, path=HERE / "calibration.json"):
        c = json.loads(Path(path).read_text())
        self.edges, self.fake, self.bands = c["edges"], c["fake_pct"], c["bands"]

    def __call__(self, score):
        pct = self.fake[bisect.bisect_right(self.edges, score)]
        verdict = "fake" if pct >= self.bands["fake"] else "real" if pct <= self.bands["real"] else "unsure"
        return verdict, pct
