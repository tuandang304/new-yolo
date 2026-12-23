"""VisDrone2019-DET download, conversion and audit.

Layout produced under <root> (readable by both Ultralytics and RF-DETR's YOLO reader):
  data.yaml
  {train,valid,test}/images/*.jpg      (symlinks into the extracted zips)
  {train,valid,test}/labels/*.txt      (YOLO cls cx cy w h, normalised)
  coco_{valid,test}.json               (COCO GT for the unified evaluator)
  ignore_{valid,test}.json             (per-image ignore boxes: VisDrone cat 0 'ignored regions' + cat 11 'others')
  manifest.json                        (zip SHA256, per-split counts, file-list SHA256)
masked_train() adds <root>_masked for runs that set train.mask_ignore.

Annotation rows are x,y,w,h,score,category,truncation,occlusion. A box is kept as GT when
score == 1 and category in 1..10; category 0 and 11 become ignore regions.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
UAVDT_NAMES = ["car", "truck", "bus"]
UAVDT_URL = "https://www.kaggle.com/api/v1/datasets/download/myncoder0908/uavdt-dataset"  # UAV-benchmark-M frames + original GT files
# Official UAVDT-DET test sequences (the 20 with published detector results in UAV-benchmark-MOTD_v1.0/RES_DET); the other 30 train.
UAVDT_TEST = ["M0203", "M0205", "M0208", "M0209", "M0403", "M0601", "M0602", "M0606", "M0701", "M0801", "M0802", "M1001",
              "M1004", "M1007", "M1009", "M1101", "M1301", "M1302", "M1303", "M1401"]
ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
SPLITS = {"train": "VisDrone2019-DET-train", "valid": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(".part")
    print(f"[data] downloading {url}", flush=True)
    for wait in (10, 30, 60, 120, None):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
                size = r.headers.get("Content-Length")
                if size and f.tell() != int(size):  # a dropped connection can also end the stream without an error
                    raise ConnectionError(f"got {f.tell()} of {size} bytes")
            break
        except OSError as e:
            if wait is None:
                raise
            print(f"[data] download failed ({e}), retrying in {wait} s", flush=True)
            time.sleep(wait)
    tmp.rename(dst)


def _convert_split(src: Path, out: Path, split: str) -> dict:
    img_dir, lab_dir = out / split / "images", out / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    images, anns, ignores = [], [], {}
    n_gt = n_ign = n_bad = 0
    for img_id, img_path in enumerate(sorted((src / "images").glob("*.jpg"))):
        link = img_dir / img_path.name
        if not link.exists():
            os.symlink(img_path.resolve(), link)
        w, h = Image.open(img_path).size
        images.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        rows = (src / "annotations" / f"{img_path.stem}.txt").read_text().strip().splitlines()
        lines, ign = [], []
        for row in rows:
            v = [int(x) for x in row.strip().rstrip(",").split(",")[:8]]
            x, y, bw, bh, score, cat = v[:6]
            # clip to image
            x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
            if x1 <= x0 or y1 <= y0:
                n_bad += 1
                continue
            if cat in (0, 11) or score == 0:
                ign.append([x0, y0, x1 - x0, y1 - y0])
                n_ign += 1
                continue
            cls = cat - 1
            assert 0 <= cls < 10, row
            cw, ch = x1 - x0, y1 - y0
            lines.append(f"{cls} {(x0 + cw / 2) / w:.6f} {(y0 + ch / 2) / h:.6f} {cw / w:.6f} {ch / h:.6f}")
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cls, "bbox": [x0, y0, cw, ch],
                         "area": cw * ch, "iscrowd": 0})
            n_gt += 1
        (lab_dir / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        ignores[img_id] = ign
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": n, "supercategory": "visdrone"} for i, n in enumerate(NAMES)]}
    if split != "train":
        (out / f"coco_{split}.json").write_text(json.dumps(coco))
        (out / f"ignore_{split}.json").write_text(json.dumps(ignores))
    listing = hashlib.sha256("\n".join(i["file_name"] for i in images).encode()).hexdigest()
    return {"images": len(images), "gt_boxes": n_gt, "ignore_boxes": n_ign, "degenerate_dropped": n_bad,
            "filelist_sha256": listing}


def prepare(root: str | Path, cache: str | Path | None = None, splits: list[str] | None = None) -> Path:
    """Download + convert VisDrone into `root`. Idempotent (skips when manifest exists). `splits` limits the download
    (e.g. ["valid"] for latency-only nodes on a slow link); data.yaml then lists only what exists."""
    root = Path(root)
    mf = root / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {"source": ASSETS, "splits": {}}
    want = [s for s in SPLITS if not splits or s in splits]
    if all(s in manifest["splits"] for s in want):  # a split-limited root gains missing splits on a later call
        return root
    cache = Path(cache or root.parent / "visdrone_zips")
    cache.mkdir(parents=True, exist_ok=True)
    raw = root.parent / "visdrone_raw"
    for split, name in SPLITS.items():
        if split not in want or split in manifest["splits"]:
            continue
        z = cache / f"{name}.zip"
        _download(f"{ASSETS}/{name}.zip", z)
        if not (raw / name).exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(raw)
        stats = _convert_split(raw / name, root, split)
        stats["zip_sha256"] = sha256(z)
        manifest["splits"][split] = stats
        print(f"[data] {split}: {stats}", flush=True)
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(NAMES)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return root


def use_names(names: list[str]) -> None:
    """Switch the class list in place: evaluate, predict and qualitative import the NAMES object."""
    NAMES[:] = names


def _uavdt_seq(rows: str) -> dict[int, list[list[int]]]:
    by: dict[int, list[list[int]]] = {}
    for row in rows.split():
        v = [int(float(x)) for x in row.split(",")]
        by.setdefault(v[0], []).append(v)
    return by


def prepare_uavdt(root: str | Path, train_step: int = 5, test_step: int = 1, zip_path: str | Path | None = None) -> Path:
    """UAVDT-DET with the official sequence split, in the layout of prepare() (splits train and test; val in data.yaml is a
    100-image train sample that only feeds the training log, because UAVDT has no validation split).
    Frames are 30 fps video, so training keeps every `train_step`-th frame. GT rows: frame, id, x, y, w, h, out-of-view,
    occlusion, class (1 car, 2 truck, 3 bus); *_gt_ignore.txt boxes become the evaluator's ignore regions."""
    import io
    use_names(UAVDT_NAMES)
    root = Path(root)
    if (root / "manifest.json").exists():
        return root
    z = Path(zip_path or root.parent / "uavdt.zip")
    if not zip_path:
        root.parent.mkdir(parents=True, exist_ok=True)
        _download(UAVDT_URL, z)
    manifest = {"source": UAVDT_URL, "train_step": train_step, "test_step": test_step, "splits": {}}
    with zipfile.ZipFile(z) as zf:
        frames: dict[str, list[str]] = {}
        for n in sorted(zf.namelist()):
            if n.endswith(".jpg"):
                frames.setdefault(Path(n).parent.name, []).append(n)
        gt_dir = next(str(Path(n).parent) for n in zf.namelist() if n.endswith("_gt_whole.txt"))
        assert len(frames) == 50 and set(UAVDT_TEST) <= set(frames), sorted(frames)
        for split, step in (("train", train_step), ("test", test_step)):
            seqs = [s for s in sorted(frames) if (s in UAVDT_TEST) == (split == "test")]
            (root / split / "images").mkdir(parents=True, exist_ok=True)
            (root / split / "labels").mkdir(parents=True, exist_ok=True)
            images, anns, ignores, n_bad = [], [], {}, 0
            for s in seqs:
                gt = _uavdt_seq(zf.read(f"{gt_dir}/{s}_gt_whole.txt").decode())
                ig = _uavdt_seq(zf.read(f"{gt_dir}/{s}_gt_ignore.txt").decode())
                for member in frames[s][::step]:
                    fr, name, iid = int(Path(member).stem[3:]), f"{s}_{Path(member).name}", len(images)
                    data = zf.read(member)
                    w, h = Image.open(io.BytesIO(data)).size
                    (root / split / "images" / name).write_bytes(data)
                    images.append({"id": iid, "file_name": name, "width": w, "height": h})
                    clip = lambda v: (max(0, v[2]), max(0, v[3]), min(w, v[2] + v[4]), min(h, v[3] + v[5]))
                    ignores[iid] = [[a, b, c - a, d - b] for a, b, c, d in map(clip, ig.get(fr, [])) if c > a and d > b]
                    lines = []
                    for v in gt.get(fr, []):
                        x0, y0, x1, y1 = clip(v)
                        if x1 <= x0 or y1 <= y0:
                            n_bad += 1
                            continue
                        cls, bw, bh = v[8] - 1, x1 - x0, y1 - y0
                        assert 0 <= cls < 3, (s, v)
                        lines.append(f"{cls} {(x0 + bw / 2) / w:.6f} {(y0 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cls, "bbox": [x0, y0, bw, bh],
                                     "area": bw * bh, "iscrowd": 0})
                    (root / split / "labels" / name).with_suffix(".txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            if split == "test":
                cats = [{"id": i, "name": n, "supercategory": "uavdt"} for i, n in enumerate(NAMES)]
                (root / "coco_test.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
                (root / "ignore_test.json").write_text(json.dumps(ignores))
            manifest["splits"][split] = {"sequences": len(seqs), "images": len(images), "gt_boxes": len(anns),
                                         "ignore_boxes": sum(map(len, ignores.values())), "degenerate_dropped": n_bad}
            print(f"[data] uavdt {split}: {manifest['splits'][split]}", flush=True)
    names = sorted(p.name for p in (root / "train" / "images").iterdir())
    pick = random.Random(0).sample(names, min(100, len(names)))
    (root / "trainlog.txt").write_text("".join(f"./train/images/{n}\n" for n in sorted(pick)))
    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: train/images\nval: trainlog.txt\ntest: test/images\n"
                                    f"nc: {len(NAMES)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return root


def masked_train(root: Path, fill: int = 114) -> Path:
    """Copy of the dataset whose TRAIN images have VisDrone ignore regions painted out and whose train labels drop
    boxes >50% inside one, mirroring the evaluator. Val/test stay as they are; `root` is left untouched."""
    out = root.parent / f"{root.name}_masked"
    if (out / "data.yaml").exists():
        return out
    raw = root.parent / "visdrone_raw" / SPLITS["train"]
    (out / "train" / "images").mkdir(parents=True, exist_ok=True)
    (out / "train" / "labels").mkdir(parents=True, exist_ok=True)
    os.symlink((root / "valid").resolve(), out / "valid")
    if (root / "test").exists():
        os.symlink((root / "test").resolve(), out / "test")
    frac, n_drop, n_box = [], 0, 0
    for link in sorted((root / "train" / "images").iterdir()):
        lab = (root / "train" / "labels" / link.name).with_suffix(".txt")
        lines = lab.read_text().splitlines()
        im = Image.open(link).convert("RGB")
        w, h = im.size
        ign = []
        ann = raw / "annotations" / f"{link.stem}.txt"
        for row in ann.read_text().strip().splitlines():
            x, y, bw, bh, score, cat = [int(v) for v in row.strip().rstrip(",").split(",")[:6]]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)  # same clipping as _convert_split
            if (cat in (0, 11) or score == 0) and x1 > x0 and y1 > y0:
                ign.append([x0, y0, x1 - x0, y1 - y0])
        keep = []
        for ln in lines:
            _, cx, cy, bw, bh = ln.split()
            bw, bh = float(bw) * w, float(bh) * h
            x0, y0 = float(cx) * w - bw / 2, float(cy) * h - bh / 2
            cov = max((max(0., min(x0 + bw, a + c) - max(x0, a)) * max(0., min(y0 + bh, b + d) - max(y0, b))
                       for a, b, c, d in ign), default=0.)
            if cov <= 0.5 * bw * bh:
                keep.append(ln)
        n_drop += len(lines) - len(keep)
        n_box += len(lines)
        if ign:
            draw = ImageDraw.Draw(im)
            mask = Image.new("L", im.size, 0)
            md = ImageDraw.Draw(mask)
            for a, b, c, d in ign:
                draw.rectangle([a, b, a + c - 1, b + d - 1], fill=(fill, fill, fill))
                md.rectangle([a, b, a + c - 1, b + d - 1], fill=1)
            frac.append(sum(mask.getdata()) / (w * h))
            im.save(out / "train" / "images" / link.name, quality=95)
        else:
            frac.append(0.)
            os.symlink(link.resolve(), out / "train" / "images" / link.name)
        (out / "train" / "labels" / lab.name).write_text("\n".join(keep) + ("\n" if keep else ""))
    (out / "data.yaml").write_text((root / "data.yaml").read_text().replace(f"path: {root.resolve()}", f"path: {out.resolve()}"))
    shutil.copy(root / "manifest.json", out / "manifest.json")
    print(f"[data] masked train: {len(frac)} images, mean masked area {100 * sum(frac) / len(frac):.2f}%, "
          f"images with a mask {sum(f > 0 for f in frac)}, labels dropped {n_drop}/{n_box}", flush=True)
    return out


def make_subset(root: Path, out: Path, n: dict[str, int], seed: int = 0) -> Path:
    """Smoke-test subset: first-n random images per split, symlinked, with re-indexed COCO GT."""
    if (out / "data.yaml").exists():
        return out
    rng = random.Random(seed)
    for split, k in n.items():
        if not (root / split / "images").is_dir():  # UAVDT has no validation split
            continue
        names = sorted(p.name for p in (root / split / "images").iterdir())
        keep = sorted(rng.sample(names, min(k, len(names))))
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        for name in keep:
            os.symlink((root / split / "images" / name).resolve(), out / split / "images" / name)
            lab = Path(name).with_suffix(".txt").name
            shutil.copy(root / split / "labels" / lab, out / split / "labels" / lab)
        if split != "train":
            coco = json.loads((root / f"coco_{split}.json").read_text())
            ign = json.loads((root / f"ignore_{split}.json").read_text())
            ids = {im["id"] for im in coco["images"] if im["file_name"] in set(keep)}
            coco["images"] = [im for im in coco["images"] if im["id"] in ids]
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
            (out / f"coco_{split}.json").write_text(json.dumps(coco))
            (out / f"ignore_{split}.json").write_text(json.dumps({k2: v for k2, v in ign.items() if int(k2) in ids}))
    text = (root / "data.yaml").read_text().replace(f"path: {root.resolve()}", f"path: {out.resolve()}")
    (out / "data.yaml").write_text(text)
    shutil.copy(root / "manifest.json", out / "manifest.json")
    return out


def figure_samples(root: Path, k: int = 16, seed: int = 2026, split: str = "test") -> list[str]:
    """Fixed qualitative sample set (test-dev by default): stratified by GT-count quartile, deterministic."""
    coco = json.loads((root / f"coco_{split}.json").read_text())
    counts = {im["id"]: 0 for im in coco["images"]}
    for a in coco["annotations"]:
        counts[a["image_id"]] += 1
    by_id = {im["id"]: im["file_name"] for im in coco["images"]}
    order = sorted(counts, key=lambda i: (counts[i], by_id[i]))
    q = len(order) // 4
    rng = random.Random(seed)
    picked = []
    for b in range(4):
        bucket = order[b * q:(b + 1) * q if b < 3 else len(order)]
        picked += rng.sample(bucket, k // 4)
    return sorted(by_id[i] for i in picked)
