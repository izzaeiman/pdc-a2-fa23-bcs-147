"""PDC Assignment 2 - Food-101 training / retraining script (runs as a Kaggle kernel on GPU T4 x2).

First run  (checkpoint dataset has no model.pt): ImageNet-pretrained ResNet-50, all of train.txt, EPOCHS_FIRST epochs.
Later runs (checkpoint dataset has model.pt):    load it, 5 epochs on the new batch rows + 30,000 random train.txt images.
Accuracy is always top-1 on test.txt.  Outputs in /kaggle/working: model.pt, metrics.json, train_log.json
"""
import glob, io, json, os, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-147"
SEED, TRAIN_FRAC, TEST_FRAC = 1761651346, 0.7, 0.2
EPOCHS_FIRST, EPOCHS_RETRAIN, RETRAIN_EXTRA = 20, 5, 30000
BATCH, WORKERS = 128, 4
OUT = Path("/kaggle/working")
log = {}


def p(*a):
    print(*a, flush=True)


# ---------------- locate inputs ----------------
def find_food_dir():
    hits = glob.glob("/kaggle/input/**/meta/classes.txt", recursive=True)
    if not hits:  # fallback: dataset mounted as a .zip -> extract once to local scratch
        zips = [z for z in glob.glob("/kaggle/input/**/*.zip", recursive=True) if "food" in z.lower()]
        p(f"meta/classes.txt not found, extracting {zips}")
        if zips:
            os.makedirs("/kaggle/tmp", exist_ok=True)
            os.system(f"cd /kaggle/tmp && unzip -q '{zips[0]}'")
            hits = glob.glob("/kaggle/tmp/**/meta/classes.txt", recursive=True)
    if not hits:
        sys.exit("Food-101 meta/classes.txt not found")
    return Path(hits[0]).parent.parent


def find_file(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits


# identical to split.py (Appendix A)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---------------- data ----------------
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_TRAIN = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
TF_TEST = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ByteCache:
    """All JPEG files read ONCE into one uint8 buffer with 64 parallel readers.
    Reading files one by one from /kaggle/input inside DataLoader workers is I/O-latency bound
    (~110 img/s); after this, workers only decode from RAM. One numpy buffer (not a list of bytes)
    so forked workers share it without copy-on-write."""
    def __init__(self, ids, img_dir):
        from concurrent.futures import ThreadPoolExecutor
        import numpy as np
        t0 = time.time()
        def rd(i):
            with open(img_dir / f"{i}.jpg", "rb") as f:
                return f.read()
        with ThreadPoolExecutor(64) as ex:
            blobs = list(ex.map(rd, ids, chunksize=64))
        sizes = np.fromiter((len(b) for b in blobs), dtype=np.int64, count=len(blobs))
        self.off = np.zeros(len(blobs) + 1, dtype=np.int64); np.cumsum(sizes, out=self.off[1:])
        self.buf = np.empty(int(self.off[-1]), dtype=np.uint8)
        for k, b in enumerate(blobs):
            self.buf[self.off[k]:self.off[k + 1]] = np.frombuffer(b, dtype=np.uint8)
        del blobs
        self.index = {i: k for k, i in enumerate(ids)}
        p(f"cached {len(ids)} images ({self.off[-1] / 1e9:.2f} GB) in {time.time() - t0:.0f}s")

    def get(self, iid):
        k = self.index[iid]
        return io.BytesIO(self.buf[self.off[k]:self.off[k + 1]].tobytes())


class Food(Dataset):
    def __init__(self, items, cache, tf):
        self.items, self.cache, self.tf = items, cache, tf  # items: (image_id, class_index)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        im = Image.open(self.cache.get(iid))
        im.draft("RGB", (192, 192))  # JPEG decoded at 1/2 scale (512x384 -> 256x192): ~3x faster
        return self.tf(im.convert("RGB")), y


def loader(items, cache, train):
    return DataLoader(Food(items, cache, TF_TRAIN if train else TF_TEST), batch_size=BATCH,
                      shuffle=train, num_workers=WORKERS, pin_memory=True, drop_last=train,
                      persistent_workers=True, prefetch_factor=4)


# ---------------- train / eval ----------------
def run_epoch(model, dl, opt, sched, scaler, dev):
    model.train()
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    tot, n, t0 = 0.0, 0, time.time()
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item() * len(y); n += len(y)
    return tot / max(n, 1), time.time() - t0


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval()
    ok = n = 0
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x).argmax(1).cpu()
        ok += (pred == y).sum().item(); n += len(y)
    return ok / n


def make_opt(model, lr, steps):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    return opt, sched


def main():
    t_start = time.time()
    ngpu = torch.cuda.device_count()
    p(f"GPU count: {ngpu}", [torch.cuda.get_device_name(i) for i in range(ngpu)])
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    random.seed(SEED); torch.manual_seed(SEED)

    food = find_food_dir()
    img_dir = food / "images"
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    classes = sorted({i.split("/")[0] for i in train_ids})
    cidx = {c: k for k, c in enumerate(classes)}
    p(f"food-101 at {food}: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    (OUT / "train.txt").write_text("\n".join(train_ids))   # same files split.py writes
    (OUT / "test.txt").write_text("\n".join(test_ids))
    test_items = [(i, cidx[i.split('/')[0]]) for i in test_ids]

    ckpts = [f for f in find_file("model.pt") if "checkpoint" in f]
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if not ckpts else None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    if not ckpts:  # ---------------- FIRST RUN ----------------
        mode, batch_name = "first", "none"
        items = [(i, cidx[i.split('/')[0]]) for i in train_ids]
        cache = ByteCache(train_ids + test_ids, img_dir)
        dl = loader(items, cache, True)
        dl_test = loader(test_items, cache, False)
        scaler = torch.amp.GradScaler()
        # time one epoch on 1 GPU (throw-away copy of the model)
        m1 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m1.fc = nn.Linear(m1.fc.in_features, len(classes))
        m1 = m1.to(dev).to(memory_format=torch.channels_last)
        o1, s1 = make_opt(m1, 0.02, len(dl))
        _, t1 = run_epoch(m1, dl, o1, s1, scaler, dev)
        log["epoch_seconds_1gpu"] = round(t1, 1)
        p(f"1-GPU epoch time: {t1:.1f}s"); del m1, o1, s1; torch.cuda.empty_cache()
        # real training on all GPUs
        model = model.to(dev).to(memory_format=torch.channels_last)
        net = nn.DataParallel(model) if ngpu > 1 else model
        epochs, lr = EPOCHS_FIRST, 0.03
        prev = None
    else:  # ---------------- RETRAIN ----------------
        mode = "retrain"
        ck = torch.load(ckpts[0], map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        prev = None
        mj = [f for f in find_file("metrics.json") if "checkpoint" in f]
        if mj:
            prev = json.load(open(mj[0]))
        csvs = [f for f in find_file("*.csv") if "batches" in f]
        rows = []
        for f in csvs:
            import csv
            for r in csv.DictReader(open(f)):
                if r.get("image_id") and r.get("label") in cidx:
                    rows.append((r["image_id"].strip(), cidx[r["label"].strip()]))
        batch_name = Path(csvs[-1]).stem if csvs else "none"
        p(f"retrain: checkpoint={ckpts[0]} batch files={csvs} batch rows={len(rows)}")
        rnd = random.Random(SEED + int(time.time()))
        extra = rnd.sample(train_ids, RETRAIN_EXTRA)
        items = rows + [(i, cidx[i.split('/')[0]]) for i in extra]
        cache = ByteCache(sorted({i for i, _ in rows} | set(extra) | set(test_ids)), img_dir)
        dl = loader(items, cache, True)
        dl_test = loader(test_items, cache, False)
        scaler = torch.amp.GradScaler()
        model = model.to(dev).to(memory_format=torch.channels_last)
        net = nn.DataParallel(model) if ngpu > 1 else model
        epochs, lr = EPOCHS_RETRAIN, 0.004

    opt, sched = make_opt(net, lr, epochs * len(dl))
    t_train = time.time()
    hist = []
    for ep in range(epochs):
        loss, te = run_epoch(net, dl, opt, sched, scaler, dev)
        acc = evaluate(net, dl_test, dev) if (ep == epochs - 1 or ep % 3 == 2) else None
        hist.append({"epoch": ep + 1, "loss": round(loss, 4), "epoch_seconds": round(te, 1), "test_acc": acc})
        p(f"epoch {ep + 1}/{epochs} loss={loss:.4f} time={te:.1f}s" + (f" test_acc={acc:.4f}" if acc is not None else ""))
    train_min = (time.time() - t_train) / 60
    acc = hist[-1]["test_acc"]

    if mode == "first":
        log["epoch_seconds_2gpu"] = hist[0]["epoch_seconds"]
        gpus, train_minutes = ngpu, round(train_min, 1)
    else:
        gpus = prev.get("gpus", ngpu) if prev else ngpu
        train_minutes = prev.get("train_minutes", round(train_min, 1)) if prev else round(train_min, 1)

    torch.save({"state_dict": model.state_dict(), "classes": classes, "arch": "resnet50"}, OUT / "model.pt")
    metrics = {"accuracy": round(acc, 4), "model_version": "pending", "trained_on_batch": batch_name,
               "gpus": gpus, "train_minutes": train_minutes, "student_id": STUDENT_ID}
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    log.update({"mode": mode, "gpu_count_this_run": ngpu, "epochs": hist, "accuracy": acc,
                "train_minutes_this_run": round(train_min, 1),
                "kaggle_minutes_total": round((time.time() - t_start) / 60, 1),
                "previous_accuracy": prev.get("accuracy") if prev else None})
    json.dump(log, open(OUT / "train_log.json", "w"), indent=2)
    p("METRICS", json.dumps(metrics)); p("LOG", json.dumps(log))


if __name__ == "__main__":
    main()
