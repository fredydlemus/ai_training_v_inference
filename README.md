# AI Training VS Inference
 
Trains a small neural network on the scikit-learn digits dataset. It saves a checkpoint every 5 epochs, so an interrupted run resumes where it left off.
 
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
docker build -t digits-train:0.1.0 .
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
 
## Configuration
 
| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | `60` | Total number of epochs |
| `HIDDEN_LAYERS` | `2048,1024` | Hidden layer sizes; use `128,64` for quick runs |
| `MODEL_DIR` | `/models` | Where the checkpoint and weights are stored |
 
If you change `HIDDEN_LAYERS`, delete the existing checkpoint first; otherwise the script stops with an error.
 
## Start from scratch
 
```bash
rm -f models/*                    # Python
docker volume rm digits-models    # Docker
```