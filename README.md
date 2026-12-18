# AI Training VS Inference
 
Trains a small neural network on the scikit-learn digits dataset. It saves a checkpoint every 5 epochs, so an interrupted run resumes where it left off, both locally and as Kubernetes job.
 
## Run with Python
 
Tested with Python 3.13.
 
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
 
mkdir -p models
export MODEL_DIR=./models
python digits/train.py
```
 
## Run with Docker
 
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

## Run on Kubernetes
 
| File | Purpose |
|---|---|
| `k8s/pv.yaml` | 1Gi `hostPath` volume at `/opt/models` on the node |
| `k8s/pvc.yaml` | Claim that gives the Job access to that volume |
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
| `EPOCHS` | `60` | Total number of epochs |
| `HIDDEN_LAYERS` | `2048,1024` | Hidden layer sizes; use `128,64` for quick runs |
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