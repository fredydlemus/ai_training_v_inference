# AI Training VS Inference
 
Trains a small neural network to recognize handwritten digits, then serves it over HTTP. The goal is to compare how both workloads behave:

| | Training | Inference |
|---|---|---|
| Script | `digits/train.py` | `digits/server.py` |
| Lifetime | Runs until it finishes | Runs until it's stopped |
| Work | 60 passes over the dataset | One pass per request |
| Access to `/models` | Writes the checkpoint and weights | Only reads the weights |
| After a crash | Resumes from the last checkpoint | Reloads the weights and keeps serving |

Training saves a checkpoint every 5 epochs, so an interrupted run resumes where it left off, both locally and as a Kubernetes Job.
 
## Train with Python
 
Tested with Python 3.13.
 
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
 
mkdir -p models
export MODEL_DIR=./models
python digits/train.py
```
 
## Train with Docker
 
```bash
docker build -f Dockerfile.train -t digits-train:0.1.0 .
docker run --name t1 -v digits-models:/models digits-train:0.1.0
```
 
## Test resuming
 
While the container is training, kill it from another terminal after epoch 10:
 
```bash
docker kill t1
docker rm t1
```
 
Then start a new one with the same volume:
 
```bash
docker run --rm -v digits-models:/models digits-train:0.1.0
```
 
The first line should be `Resuming from checkpoint at epoch 10`, or the last multiple of 5 that was saved.

## Run the inference server

Train the model first: the server needs the exported weights and doesn't start without them.

With Python, using the weights in `./models`:

```bash
MODEL_DIR=./models python digits/server.py
```

Or with Docker, using the weights in the `digits-models` volume:

```bash
docker build -f Dockerfile.inference -t digits-inference:0.1.0 .
docker run --rm --name inference -p 8000:8000 -v digits-models:/models:ro digits-inference:0.1.0
```

Send it an image from another terminal. Each image is 64 pixels (8x8) with values from 0 to 16:

```bash
curl -sS localhost:8000/predict -d '{"pixels": [0,0,2,12,12,12,9,2,0,0,9,15,12,13,16,5,0,0,12,8,0,8,10,0,0,1,16,3,3,15,2,0,0,1,3,0,12,7,0,0,0,0,0,4,13,0,0,0,0,0,0,13,9,0,0,0,0,0,3,15,3,0,0,0]}'
```

The response looks like this; `pod` is the name of the container or pod that answered:

```json
{"digit": 7, "confidence": 0.999, "inference_ms": 0.49, "pod": "2e7182c59a60"}
```

| Request | Response |
|---|---|
| `GET /healthz` | `200` once the weights are loaded |
| `POST /predict` | `200` with the prediction, or `400` if the input isn't valid |

The weights are only read at startup, so restart the server after training again.

## Train on Kubernetes
 
| File | Purpose |
|---|---|
| `k8s/storage.yaml` | 1Gi `hostPath` volume at `/opt/models` on the node, and the claim that gives the Job access to it |
| `k8s/job.yaml` | Runs the training, with up to 3 retries |
 
Start the training and follow it:
 
```bash
kubectl apply -f k8s/
kubectl get pv,pvc
kubectl logs -f job/train-digits
```
 
To test resuming, delete the pod after the first checkpoint. The Job creates a new one:
 
```bash
kubectl delete pod -l job-name=train-digits --grace-period=0 --force
kubectl get pods -w
kubectl logs -f job/train-digits
```
 
`--force` simulates a crash. Without it, the script keeps training for up to 30 seconds, because Python ignores `SIGTERM` when it runs as PID 1.
 
### Notes
 
- **Lab use only:** `hostPath` ties the data to one node. Use a StorageClass on a real cluster.
- **Permissions:** the image runs as UID 1000, and `fsGroup` doesn't apply to `hostPath`, so an init container changes the owner of `/models`.
- **CPU:** the request is low so the pod fits on a small node. Training slows down when the node is busy.
- **Changing the Job:** its pod template is immutable. Run `kubectl delete job train-digits` before applying changes; the checkpoint is kept.
 
### Use your own image
 
The Job pulls the public image `ghcr.io/fredydlemus/digits-train:0.1.0`, so you don't need to build anything to run it.
 
If you change the code, push the image to your own registry. For example, on GitHub Container Registry:
 
```bash
export IMAGE=ghcr.io/<your-github-username>/digits-train:0.1.0
 
docker login ghcr.io -u <your-github-username>
docker build --platform linux/amd64 -f Dockerfile.train -t "$IMAGE" .
docker push "$IMAGE"
```
 
Log in with a classic personal access token that has the `write:packages` scope, and write your username in lowercase in the image name. Then set your image in both places in `k8s/job.yaml` (`fix-permissions` and `train`), and make the package public or add an `imagePullSecret`.

## Configuration
 
| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | `60` | Total number of epochs (training only) |
| `HIDDEN_LAYERS` | `2048,1024` | Hidden layer sizes; use `128,64` for quick runs (training only) |
| `MODEL_DIR` | `/models` | Where the checkpoint and weights are stored |
 
If you change `HIDDEN_LAYERS`, delete the existing checkpoint first; otherwise the script stops with an error.
 
## Start from scratch
 
```bash
# Python
rm -f models/*
 
# Docker
docker volume rm digits-models
 
# Kubernetes (run the second command on the node)
kubectl delete job train-digits
sudo rm -f /opt/models/*
```