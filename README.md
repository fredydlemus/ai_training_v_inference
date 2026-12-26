# AI Training VS Inference
 
Trains a small neural network to recognize handwritten digits, then serves it over HTTP. The goal is to compare how both workloads behave:

| | Training | Inference |
|---|---|---|
| Script | `digits/train.py` | `digits/server.py` |
| Kubernetes object | Job | Deployment with 2 replicas and a Service |
| Lifetime | Runs until it finishes | Runs until it's stopped |
| Work | 60 passes over the dataset | One pass per request |
| Access to `/models` | Writes the checkpoint and a new version per run | Only reads one version |
| When a pod dies | Stops, then resumes from the last checkpoint | The other replica keeps answering |

Training saves a checkpoint every 5 epochs, so an interrupted run resumes where it left off, both locally and as a Kubernetes Job. It only exports the weights if the test accuracy reaches `MIN_ACCURACY`. Each run is saved as a new version with its metrics, and the server loads the latest one unless you pin another.
 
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

Train the model first: the server needs an exported version and doesn't start without one.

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
{"digit": 7, "confidence": 0.999, "model_version": "20261226T120000Z", "inference_ms": 0.49, "pod": "2e7182c59a60"}
```

| Request | Response |
|---|---|
| `GET /healthz` | `200` once the weights are loaded |
| `POST /predict` | `200` with the prediction, or `400` if the input isn't valid |

The server loads a version only at startup, so restart it after training again to serve the new one.

## Model versions

Each training run gets its own folder, named after the UTC time it finished:

```
models/
  checkpoint.joblib          # only while a run is unfinished or was rejected
  latest                     # the version the server loads by default
  versions/
    20261226T120000Z/
      digits-weights.npz     # only if the accuracy reached MIN_ACCURACY
      metrics.json
```

`metrics.json` records the test accuracy, the threshold, whether the weights were exported, the training settings, the image version and the scikit-learn version. Rejected runs keep their metrics too, so you can see every attempt.

`latest` only changes once a new version is complete. After an export, the checkpoint is deleted, so the next run trains a new model.

To serve another version, set `MODEL_VERSION`. On Kubernetes:

```bash
kubectl set env deployment/digits-api MODEL_VERSION=20261226T120000Z
kubectl set env deployment/digits-api MODEL_VERSION-   # back to latest
```

## Train on Kubernetes
 
| File | Purpose |
|---|---|
| `k8s/storage.yaml` | 1Gi `hostPath` volume at `/opt/models` on the node, and the claim that gives the Job access to it |
| `k8s/job.yaml` | Runs the training, with up to 3 retries, or none if the accuracy is too low |
 
Start the training and follow it:
 
```bash
kubectl apply -f k8s/storage.yaml -f k8s/job.yaml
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

If the test accuracy is below `MIN_ACCURACY`, the Job fails right away instead of retrying, because a retry would resume from the last checkpoint and get the same accuracy. To try it, delete the previous Job, set `MIN_ACCURACY` to `0.999` in `k8s/job.yaml`, apply it, and check why the Job failed once its pod stops:

```bash
kubectl get pods -l job-name=train-digits
kubectl get job train-digits -o jsonpath='{range .status.conditions[*]}{.type}={.reason}{"\n"}{end}'
```

There is a single failed pod, the reason is `PodFailurePolicy`, the new version folder only has `metrics.json`, and `latest` still points to the previous version, if there is one.
 
## Serve on Kubernetes

| File | Purpose |
|---|---|
| `k8s/deployment.yaml` | Runs 2 replicas of the inference server, with the volume mounted as read-only |
| `k8s/service.yaml` | Gives the replicas a single address inside the cluster, `http://digits-api` |

Wait for the training to finish before deploying. Without an exported version, the pods crash on startup:

```bash
kubectl wait --for=condition=complete job/train-digits --timeout=30m
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/digits-api
```

Send 10 requests from a temporary pod:

```bash
kubectl run test --rm -it --restart=Never --image=curlimages/curl --command -- sh -c '
for i in $(seq 10); do
  curl -sS http://digits-api/predict -d "{\"pixels\": [0,0,2,12,12,12,9,2,0,0,9,15,12,13,16,5,0,0,12,8,0,8,10,0,0,1,16,3,3,15,2,0,0,1,3,0,12,7,0,0,0,0,0,4,13,0,0,0,0,0,0,13,9,0,0,0,0,0,3,15,3,0,0,0]}"
  echo
done'
```

The `pod` field shows which replica answered. Requests are spread at random, so the split isn't exactly even. If the command times out, run it again: the node may still be downloading the `curl` image.

To test availability, send requests for 30 seconds:

```bash
kubectl run test --rm -it --restart=Never --image=curlimages/curl --command -- sh -c '
for i in $(seq 60); do
  curl -sS -m 3 http://digits-api/healthz -o /dev/null -w "%{http_code}\n"
  sleep 0.5
done'
```

Meanwhile, delete one of the pods from another terminal:

```bash
kubectl get pods -l app=digits-api
kubectl delete pod <pod-name>
```

The other replica keeps answering while the Deployment creates a new pod. Before the `preStop` hook was added, a single request failed in my test at the moment the pod was deleted. The hook makes the pod wait 5 seconds before it stops, so the Service stops sending it requests first.

## Kubernetes notes
 
- **Lab use only:** `hostPath` ties the data to one node. Use a StorageClass on a real cluster.
- **Permissions:** the image runs as UID 1000, and `fsGroup` doesn't apply to `hostPath`, so an init container changes the owner of `/models`.
- **CPU:** the request is low so the pod fits on a small node. Training slows down when the node is busy.
- **Changing the Job:** its pod template is immutable. Run `kubectl delete job train-digits` before applying changes; the checkpoint is kept.
- **Updating the model:** after training again, run `kubectl rollout restart deployment/digits-api` to load the version in `latest`.
- **Stopping a pod:** a `preStop` hook waits 5 seconds before the server gets `SIGTERM`, so the Service stops sending it traffic first.
 
## Build and publish with GitHub Actions

The workflow in `.github/workflows/images.yaml` builds both images for `linux/amd64`:

| Event | What it does |
|---|---|
| Pull request to `main` | Builds the images without publishing them |
| Push to `main` | Builds the images and saves the layer cache that pull requests reuse |
| Push of a `v*` tag | Publishes the images to GHCR with the tag's version, without the `v` (`v0.2.0` becomes `0.2.0`) |

Only the publishing job can write to GHCR, and it builds without cache. To release a version:

```bash
git switch main
git pull
git tag v0.2.0
git push origin v0.2.0
```

If a package already existed before the workflow published it, give the repository access first: in the package settings, under **Manage Actions access**, add the repository with the **Write** role. Otherwise the push fails with `permission_denied: write_package`.

## Use your own images

The manifests pull two public images, so you don't need to build anything to run them:

- `ghcr.io/fredydlemus/digits-train:0.1.0`
- `ghcr.io/fredydlemus/digits-inference:0.1.0`

If you change the code, push the images to your own registry. In a fork, the workflow above does it for you when you push a `v*` tag, and publishes them under your own account. To push them by hand, for example to GitHub Container Registry:

```bash
export REGISTRY=ghcr.io/<your-github-username>

docker login ghcr.io -u <your-github-username>

docker build --platform linux/amd64 -f Dockerfile.train -t "$REGISTRY/digits-train:0.1.0" .
docker push "$REGISTRY/digits-train:0.1.0"

docker build --platform linux/amd64 -f Dockerfile.inference -t "$REGISTRY/digits-inference:0.1.0" .
docker push "$REGISTRY/digits-inference:0.1.0"
```

Log in with a classic personal access token that has the `write:packages` scope, and write your username in lowercase in the image names. Then:

1. Set your training image in both places in `k8s/job.yaml` (`fix-permissions` and `train`).
2. Set your inference image in `k8s/deployment.yaml`.
3. Make both packages public or add an `imagePullSecret`.

## Configuration
 
| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | `60` | Total number of epochs (training only) |
| `HIDDEN_LAYERS` | `2048,1024` | Hidden layer sizes; use `128,64` for quick runs (training only) |
| `MODEL_DIR` | `/models` | Where the checkpoint and the model versions are stored |
| `MODEL_VERSION` | Empty | Version to serve; empty means the one in `latest` (inference only) |
| `MIN_ACCURACY` | `0.95` | Minimum test accuracy to export the weights, from 0 to 1 (training only) |
 
If you change `HIDDEN_LAYERS`, delete the existing checkpoint first; otherwise the script stops with an error.

If the test accuracy is below `MIN_ACCURACY`, the script exits with code 3 and doesn't export the weights, so `latest` keeps pointing to the previous version, if there is one. The weights are written to a temporary file and then renamed, so the server never loads a half-written file.
 
## Start from scratch
 
```bash
# Python
rm -rf models/*
 
# Docker
docker volume rm digits-models
 
# Kubernetes (run the second command on the node)
kubectl delete job/train-digits deployment/digits-api
sudo rm -rf /opt/models/*
```