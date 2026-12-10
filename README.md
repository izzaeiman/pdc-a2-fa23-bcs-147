# pdc-a2-fa23-bcs-147 — Food-101 classifier with automated retraining

Student: Izza Eiman (FA23-BCS-147) · CSC334 Parallel and Distributed Computing, Assignment 2

| Path | What it is |
|---|---|
| `config/FA23-BCS-147.json` | personal split config (seed, fractions) |
| `split.py` | split script from Appendix A (unchanged) |
| `data/` | data batches (`batch_XX.csv`, columns `image_id,label`) — a push here triggers Jenkins |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | Kaggle kernel (GPU T4 x2): first run = ResNet-50 fine-tune on train.txt; later runs = 5 epochs on batch + 30,000 train images |
| `app/` | FastAPI service: `GET /accuracy`, `POST /predict` (multipart field `image`) |
| `Dockerfile` | CPU image that serves `app/` with the model and metrics.json from the Kaggle run |
| `jenkins/build.sh` | the Jenkins Execute-shell step (batch → Kaggle → gate → Docker Hub → redeploy) |

Docker Hub: `izzaeiman/fa23-bcs-147-food101` (`:latest`, `:build-N`).
Images are read from the Kaggle dataset `dansbecker/food-101`; they are never stored in this repo.
