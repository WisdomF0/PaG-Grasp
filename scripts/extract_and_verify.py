#!/usr/bin/env python
"""解压并校验 Grasp-Anything / Grasp-Anything++ 数据集。

- 图像分卷 image_part_aa/ab 用 ConcatReader 流式拼接后直接经 zipfile 解压，
  不生成额外的 65GB image.zip 临时副本。
- 其余 zip 按内部顶层目录自动归位到数据集根目录。
- **掩码不解压**：part_mask.zip / mask.zip 内每个 npy 为 416x416 uint8（约 173KB），
  全量解压需 760GB+ / 240GB+，远超磁盘容量；保留 zip，训练时用
  zip_reader.ZipMaskReader 按需随机读取（二值掩码解压极快）。
- 最后统计文件数并抽样读取 jpg/.pt/.pkl/.npy，打印结构报告（Stage 0 数据核验用）。

用法: /home/fyh/miniconda3/envs/soct/bin/python extract_and_verify.py [--skip-extract]
"""
import io
import os
import sys
import zipfile
import pickle
import random

DATA = "/home/fyh/data"
BASE = os.path.join(DATA, "grasp-anything")
PP = os.path.join(DATA, "grasp-anything-pp")


class ConcatReader(io.RawIOBase):
    """把多个分卷文件拼成一个可 seek 的只读文件对象。"""

    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.offsets = [0]
        for s in self.sizes:
            self.offsets.append(self.offsets[-1] + s)
        self.total = self.offsets[-1]
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            new = offset
        elif whence == 1:
            new = self.pos + offset
        else:
            new = self.total + offset
        self.pos = max(0, min(new, self.total))
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.total - self.pos
        n = min(n, self.total - self.pos)
        out = bytearray()
        while n > 0:
            idx = 0
            while idx < len(self.sizes) and self.pos >= self.offsets[idx + 1]:
                idx += 1
            if idx >= len(self.sizes):
                break
            local = self.pos - self.offsets[idx]
            chunk = min(n, self.sizes[idx] - local)
            self.files[idx].seek(local)
            data = self.files[idx].read(chunk)
            if not data:
                break
            out.extend(data)
            self.pos += len(data)
            n -= len(data)
        return bytes(out)

    def close(self):
        for f in self.files:
            f.close()
        super().close()


def top_dirs(zf):
    tops = set()
    for n in zf.namelist():
        parts = n.split("/")
        tops.add(parts[0] if len(parts) > 1 else "")
    return tops


def extract_zip(zpath, root, default_sub):
    """单一顶层目录 -> 解压到 root；否则解压到 root/default_sub。"""
    with zipfile.ZipFile(zpath) as zf:
        tops = top_dirs(zf)
        if len(tops) == 1 and "" not in tops:
            dest = root
            sub = next(iter(tops))
        else:
            dest = os.path.join(root, default_sub)
            sub = default_sub
        os.makedirs(dest, exist_ok=True)
        n = len(zf.namelist())
        print(f"[extract] {os.path.basename(zpath)} -> {dest} ({n} entries)", flush=True)
        zf.extractall(dest)
        return os.path.join(root, sub) if dest == root else dest


def extract_images():
    parts = [os.path.join(BASE, "image_part_aa"), os.path.join(BASE, "image_part_ab")]
    for p in parts:
        assert os.path.exists(p), f"missing {p}"
    with ConcatReader(parts) as cr:
        with zipfile.ZipFile(cr) as zf:
            tops = top_dirs(zf)
            if len(tops) == 1 and "" not in tops:
                dest = BASE
            else:
                dest = os.path.join(BASE, "image")
                os.makedirs(dest, exist_ok=True)
            n = len(zf.namelist())
            print(f"[extract] image parts -> {dest} ({n} entries)", flush=True)
            zf.extractall(dest)


def count_files(d):
    if not os.path.isdir(d):
        return -1
    return sum(len(fs) for _, _, fs in os.walk(d))


def verify():
    import numpy as np
    from PIL import Image
    import torch

    print("\n========== 文件数统计 ==========")
    layout = {
        BASE: ["image", "scene_description", "grasp_label_positive"],
        PP: ["grasp_instructions", "grasp_label_positive", "grasp_label_negative"],
    }
    found = {}
    for root, subs in layout.items():
        for s in subs:
            d = os.path.join(root, s)
            c = count_files(d)
            found[(root, s)] = d
            print(f"{d}: {c} files")
    for z in [os.path.join(PP, "part_mask.zip"), os.path.join(BASE, "mask.zip")]:
        with zipfile.ZipFile(z) as zf:
            n = sum(1 for x in zf.namelist() if x.endswith(".npy"))
        print(f"{z}: {n} npy entries (保留 zip，不解压)")

    random.seed(0)
    print("\n========== 抽样检查 ==========")
    img_dir = found[(BASE, "image")]
    imgs = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]
    for name in random.sample(imgs, min(3, len(imgs))):
        im = Image.open(os.path.join(img_dir, name))
        print(f"[image] {name[:16]}... size={im.size} mode={im.mode}")

    for key, exts in [((PP, "grasp_instructions"), (".pkl",)),
                      ((BASE, "scene_description"), (".pkl",)),
                      ((PP, "grasp_label_positive"), (".pt",)),
                      ((PP, "grasp_label_negative"), (".pt",)),
                      ((BASE, "grasp_label_positive"), (".pt",))]:
        d = found[key]
        if not os.path.isdir(d):
            print(f"[skip] {d} 不存在")
            continue
        files = []
        for r, _, fs in os.walk(d):
            files += [os.path.join(r, f) for f in fs if f.endswith(exts)]
        if not files:
            print(f"[warn] {d} 无 {exts} 文件")
            continue
        p = random.choice(files)
        if p.endswith(".pkl"):
            with open(p, "rb") as f:
                obj = pickle.load(f)
            desc = repr(obj)
            print(f"[pkl] {os.path.relpath(p, DATA)} type={type(obj).__name__} sample={desc[:400]}")
        elif p.endswith(".pt"):
            try:
                obj = torch.load(p, map_location="cpu", weights_only=True)
            except Exception:
                obj = torch.load(p, map_location="cpu", weights_only=False)
            if torch.is_tensor(obj):
                print(f"[pt] {os.path.relpath(p, DATA)} tensor shape={tuple(obj.shape)} dtype={obj.dtype} first_row={obj.reshape(-1, obj.shape[-1])[0].tolist() if obj.numel() else 'empty'}")
            else:
                print(f"[pt] {os.path.relpath(p, DATA)} type={type(obj).__name__} sample={repr(obj)[:400]}")
        else:
            arr = np.load(p, allow_pickle=False)
            print(f"[npy] {os.path.relpath(p, DATA)} shape={arr.shape} dtype={arr.dtype} uniq={np.unique(arr)[:10]}")

    # 掩码从 zip 内抽样
    for z in [os.path.join(PP, "part_mask.zip"), os.path.join(BASE, "mask.zip")]:
        with zipfile.ZipFile(z) as zf:
            names = [x for x in zf.namelist() if x.endswith(".npy")]
            for name in random.sample(names, 2):
                arr = np.load(io.BytesIO(zf.read(name)), allow_pickle=False)
                print(f"[npy-in-zip] {os.path.basename(z)}::{name.split('/')[-1][:20]} shape={arr.shape} dtype={arr.dtype} uniq={np.unique(arr)[:8]}")
    print("\nVERIFY DONE")


if __name__ == "__main__":
    if "--skip-extract" not in sys.argv:
        for z, root, sub in [
            (os.path.join(PP, "grasp_instructions.zip"), PP, "grasp_instructions"),
            (os.path.join(PP, "grasp_label_positive.zip"), PP, "grasp_label_positive"),
            (os.path.join(PP, "grasp_label_negative.zip"), PP, "grasp_label_negative"),
            (os.path.join(BASE, "scene_description.zip"), BASE, "scene_description"),
            (os.path.join(BASE, "grasp_label_positive.zip"), BASE, "grasp_label_positive"),
        ]:
            extract_zip(z, root, sub)
        extract_images()
    verify()