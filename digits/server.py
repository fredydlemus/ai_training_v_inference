import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
MODEL_VERSION = os.environ.get("MODEL_VERSION")

if not MODEL_VERSION:
    try:
        with open(f"{MODEL_DIR}/latest") as f:
            MODEL_VERSION = f.read().strip()
    except FileNotFoundError:
        raise SystemExit(f"No {MODEL_DIR}/latest file: train a model first or set MODEL_VERSION")

start = time.time()
weights = np.load(f"{MODEL_DIR}/versions/{MODEL_VERSION}/digits_weights.npz")
layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(len(weights.files) // 2)]
print(f"Version {MODEL_VERSION} loaded in {(time.time() - start) * 1000:.0f} ms, serving on port 8000", flush=True)

def predict(x):
    for w, b in layers[:-1]:
        x = np.maximum(x @ w + b, 0)
    scores = x @ layers[-1][0] + layers[-1][1]
    p = np.exp(scores - scores.max())
    p /= p.sum()
    return int(p.argmax()), float(p.max())

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/healthz" else 404)
        self.end_headers()

    def log_message(self, format, *args):
         if getattr(self, "path", "") != "/healthz":
            super().log_message(format, *args)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            pixels = np.array(body["pixels"], dtype=np.float32) / 16.0
            if pixels.shape != (64,):
                raise ValueError("expected 64 pixels")
        except (KeyError, TypeError, ValueError):
            self.send_response(400)
            self.end_headers()
            return

        t = time.perf_counter()
        digit, confidence = predict(pixels)
        reply = {"digit": digit, "confidence": round(confidence, 3), "model_version": MODEL_VERSION,
        "inference_ms": round((time.perf_counter() - t)*1000, 2), "pod": os.environ.get("HOSTNAME", "local")}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))        
ThreadingHTTPServer(("", 8000), Handler).serve_forever()