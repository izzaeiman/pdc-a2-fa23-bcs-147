#!/usr/bin/env bash
# Jenkins "Execute shell" step for job pdc-a2 (FA23-BCS-147).
# Needs credentials bound by Jenkins: KAGGLE_JSON (secret file), DOCKERHUB_USER / DOCKERHUB_TOKEN (username+password).
# BOOTSTRAP=true runs the first full training without a batch file.
# DEPLOY_LATEST=true skips (re)training and gates/deploys the latest finished Kaggle kernel output.
set -euo pipefail
KUSER=izzaeiman
KERNEL=$KUSER/pdc-a2-fa23-bcs-147-train
BATCH_DS=$KUSER/pdc-a2-fa23-bcs-147-batches
CKPT_DS=$KUSER/pdc-a2-fa23-bcs-147-checkpoint
IMAGE=izzaeiman/fa23-bcs-147-food101
APP_URL=${APP_URL:-http://localhost:8000}
PORT=8000
export KAGGLE_CONFIG_DIR=$WORKSPACE/.kaggle
trap 'rm -rf "$KAGGLE_CONFIG_DIR"' EXIT   # never leave the Kaggle key in the workspace
mkdir -p "$KAGGLE_CONFIG_DIR" && cp "$KAGGLE_JSON" "$KAGGLE_CONFIG_DIR/kaggle.json" && chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
W=$WORKSPACE/work && rm -rf "$W" && mkdir -p "$W/batch" "$W/out" "$W/ckpt"

# ---- (1) find the batch file added/changed by the latest commit ----
if [ "${DEPLOY_LATEST:-false}" = "true" ]; then
  echo "DEPLOY_LATEST: using the output of the last finished Kaggle run"
elif [ "${BOOTSTRAP:-false}" = "true" ]; then
  echo "BOOTSTRAP: first full training run (no batch)"
else
  BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n1 || true)
  if [ -z "$BATCH" ]; then echo "No new batch file in data/ - nothing to do."; exit 0; fi
  echo "New batch file: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"
  cp "$BATCH" "$W/batch/"
  printf '{"title":"pdc-a2-fa23-bcs-147-batches","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$BATCH_DS" > "$W/batch/dataset-metadata.json"
  kaggle datasets version -p "$W/batch" -m "jenkins build $BUILD_NUMBER: $(basename "$BATCH")"
  for i in $(seq 1 60); do
    S=$(kaggle datasets status "$BATCH_DS" 2>&1 | tail -n1); echo "dataset status: $S"
    [ "$S" = "ready" ] && break; sleep 10
  done
  [ "$S" = "ready" ] || { echo "dataset not ready"; exit 1; }
fi

if [ "${DEPLOY_LATEST:-false}" != "true" ]; then
# ---- (2) start (re)training on Kaggle, GPU T4 x2 ----
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# ---- (3) poll until finished (40 min timeout; first run allowed longer) ----
LIMIT=$([ "${BOOTSTRAP:-false}" = "true" ] && echo 300 || echo 40)
START=$(date +%s); sleep 30
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 | tail -n1); echo "$(date +%T) $S"
  case "${S,,}" in
    *complete*) break ;;
    *error*|*cancel*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$W/out" >/dev/null 2>&1 || true; tail -n 40 "$W"/out/*.log 2>/dev/null || true; exit 1 ;;
  esac
  [ $(( $(date +%s) - START )) -gt $(( LIMIT * 60 )) ] && { echo "Timeout after $LIMIT min"; exit 1; }
  sleep 30
done
fi

# ---- (4) download model.pt and metrics.json ----
kaggle kernels output "$KERNEL" -p "$W/out"
ls -la "$W/out"
grep -E "GPU count|epoch time|epoch [0-9]+/" "$W"/out/*.log 2>/dev/null | sed 's/^.*"data":"//; s/\\n".*$//' | head -n 40 || true
NEW=$(jq -r .accuracy "$W/out/metrics.json")
OLD=$(curl -s -m 15 "$APP_URL/accuracy" | jq -r '.accuracy // 0' 2>/dev/null || echo 0)
[ -z "$OLD" ] && OLD=0
echo "new accuracy = $NEW   running app accuracy = $OLD"

# ---- gate ----
if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  jq --arg v "build-$BUILD_NUMBER" '.model_version=$v' "$W/out/metrics.json" > "$W/m.json" && mv "$W/m.json" "$W/out/metrics.json"
  cat "$W/out/metrics.json"
  # new checkpoint version
  cp "$W/out/model.pt" "$W/out/metrics.json" "$W/ckpt/"
  printf '{"title":"pdc-a2-fa23-bcs-147-checkpoint","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$CKPT_DS" > "$W/ckpt/dataset-metadata.json"
  kaggle datasets version -p "$W/ckpt" -m "build-$BUILD_NUMBER acc=$NEW"
  # image
  rm -rf app/model && mkdir -p app/model && cp "$W/out/model.pt" "$W/out/metrics.json" app/model/
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker logout >/dev/null
  docker rm -f food101 >/dev/null 2>&1 || true
  docker run -d --restart always --name food101 -p $PORT:8000 "$IMAGE:build-$BUILD_NUMBER"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" >/dev/null && break; sleep 3; done
  curl -s "$APP_URL/accuracy"; echo
  docker image prune -f >/dev/null || true
  echo "model deployed"
else
  echo "model rejected"
fi
