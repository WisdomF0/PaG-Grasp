"""从 zip 中按需随机读取掩码/标注（避免全量解压占用数百 GB 磁盘）。

part_mask.zip / mask.zip 内为 416x416 uint8 二值掩码 npy，zip 内压缩率极高，
随机读取单条仅解压 ~173KB，开销可忽略。

注意：ZipFile 句柄不是进程安全的。DataLoader 多 worker 时，每个 worker
进程应各自构造 ZipMaskReader（例如在 worker_init_fn 或 Dataset 惰性初始化中），
不要跨进程共享同一实例。

用法:
    from zip_reader import ZipMaskReader
    reader = ZipMaskReader("/home/fyh/data/grasp-anything-pp/part_mask.zip")
    mask = reader.load_npy("<sha256>_0_0.npy")     # np.ndarray [416,416] uint8
    names = reader.names()                          # 全部 npy 条目名（不含目录前缀）
"""
import io
import os
import pickle
import zipfile


class ZipMaskReader:
    def __init__(self, zip_path):
        self.zip_path = zip_path
        self._zf = None
        self._index = None  # basename -> 完整条目名

    @property
    def zf(self):
        # 惰性打开：fork 出的 worker 各自持有独立句柄
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        return self._zf

    def _build_index(self):
        if self._index is None:
            self._index = {}
            for n in self.zf.namelist():
                if not n.endswith("/"):
                    self._index[os.path.basename(n)] = n
        return self._index

    def names(self):
        return list(self._build_index().keys())

    def read_bytes(self, name):
        idx = self._build_index()
        return self.zf.read(idx.get(name, name))

    def load_npy(self, name):
        import numpy as np
        return np.load(io.BytesIO(self.read_bytes(name)), allow_pickle=False)

    def load_pkl(self, name):
        return pickle.loads(self.read_bytes(name))

    def load_pt(self, name):
        import torch
        try:
            return torch.load(io.BytesIO(self.read_bytes(name)), map_location="cpu", weights_only=True)
        except Exception:
            return torch.load(io.BytesIO(self.read_bytes(name)), map_location="cpu", weights_only=False)

    def close(self):
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __getstate__(self):
        # 被 pickle（如 DataLoader 序列化 Dataset）时丢弃句柄，子进程重建
        state = self.__dict__.copy()
        state["_zf"] = None
        return state