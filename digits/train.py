import os
import time
import sys
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

EPOCHS = int(os.environ.get("EPOCHS", "60"))
# Oversized by default on purpose: slow training leaves time to kill the pod
# and test resuming. Use something like "128,64" for quick local runs.
HIDDEN_LAYERS = tuple(int(n) for n in os.environ.get("HIDDEN_LAYERS", "2048,1024").split(","))
MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
LATEST = f"{MODEL_DIR}/latest"
CHECKPOINT = f"{MODEL_DIR}/checkpoint.joblib"
MIN_ACCURACY = float(os.environ.get("MIN_ACCURACY", "0.95"))
IMAGE_VERSION = os.environ.get("IMAGE_VERSION", "dev")
LOW_ACCURACY_EXIT_CODE = 3

if not 0 <= MIN_ACCURACY <= 1:
    raise SystemExit(f"MIN_ACCURACY must be between 0 and 1, got {MIN_ACCURACY}")

def write_atomic(path, write):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16.0, y, test_size=0.2, random_state=42)

if os.path.exists(CHECKPOINT):
    model, done = joblib.load(CHECKPOINT)
    if model.hidden_layer_sizes != HIDDEN_LAYERS:
        raise SystemExit(
            f"Checkpoint uses {model.hidden_layer_sizes}, but HIDDEN_LAYERS is {HIDDEN_LAYERS}. "
            "Delete the checkpoint or restore the original value"
        )
    print(f"Resuming from checkpoint at epoch {done}", flush=True)
else:
    model, done = MLPClassifier(hidden_layer_sizes=HIDDEN_LAYERS, random_state=42), 0
    print("No checkpoint found, starting at epoch 1", flush=True)

start = time.time()
for epoch in range(done + 1, EPOCHS + 1):
    model.partial_fit(X_train, y_train, classes=np.arange(10))
    print(f"Epoch {epoch:2d}/{EPOCHS} loss {model.loss_:.4f}", flush=True)
    if epoch % 5 == 0:
        write_atomic(CHECKPOINT, lambda f: joblib.dump((model, epoch), f))
        print(f"Checkpoint saved at epoch {epoch}", flush=True)

accuracy = model.score(X_test, y_test)
print(f"Test accuracy {accuracy:.3f}, this run took {time.time() - start:.0f}s", flush=True)

now = datetime.now(timezone.utc)
version = now.strftime("%Y%m%dT%H%M%SZ")
version_dir = f"{MODEL_DIR}/versions/{version}"
os.makedirs(version_dir)

metrics = {
    "version": version,
    "finished_at": now.isoformat(timespec="seconds"),
    "test_accuracy": round(accuracy, 4),
    "min_accuracy": MIN_ACCURACY,
    "exported": accuracy >= MIN_ACCURACY,
    "epochs": EPOCHS,
    "hidden_layers": list(HIDDEN_LAYERS),
    "image_version": IMAGE_VERSION,
    "sklearn_version": sklearn.__version__,
}
write_atomic(f"{version_dir}/metrics.json", lambda f: f.write(json.dumps(metrics, indent=2).encode()))

if not metrics["exported"]:
    print(f"Test accuracy {accuracy:.3f} is below the minimum {MIN_ACCURACY:.3f}, not exporting", flush=True)
    sys.exit(LOW_ACCURACY_EXIT_CODE)

layers = {}
for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
    layers[f"w{i}"], layers[f"b{i}"] = w.astype(np.float32), b.astype(np.float32)
weights = f"{version_dir}/digits-weights.npz"
write_atomic(weights, lambda f: np.savez(f, **layers))

write_atomic(LATEST, lambda f: f.write(f"{version}\n".encode()))

if os.path.exists(CHECKPOINT):
    os.remove(CHECKPOINT)
print(f"Saved version {version} with weights {weights} ({os.path.getsize(weights) / 1024 / 1024:.1f} MiB)", flush=True)