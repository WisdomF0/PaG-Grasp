#!/usr/bin/env bash
# 下载 Grasp-Anything++ 与 Grasp-Anything 基础数据集（HuggingFace 官方公开仓库，MIT License）
# 数据落盘 /home/fyh/data；支持断点续传，重复运行即可续传/补齐。
# 用法: bash download_datasets.sh
set -u
DATA=/home/fyh/data
ARIA2=/home/fyh/miniconda3/envs/soct/bin/aria2c

mkdir -p "$DATA/grasp-anything" "$DATA/grasp-anything-pp"

"$ARIA2" -i "$DATA/aria2-input.txt" \
  --max-concurrent-downloads=2 --split=4 --max-connection-per-server=4 \
  --min-split-size=8M --continue=true --retry-wait=5 --max-tries=10 \
  --timeout=60 --connect-timeout=30 --file-allocation=none \
  --summary-interval=60 --console-log-level=warn --log-level=notice \
  --log="$DATA/aria2.log" --auto-file-renaming=false --allow-overwrite=false
rc=$?
echo "aria2 exit code: $rc"

# 字节级大小校验（与 HF API 返回的精确 size 对比）
python3 - <<'PY'
import os, sys
expected = {
    "grasp-anything-pp": {
        "grasp_instructions.zip": 1544210262,
        "grasp_label_negative.zip": 5124021498,
        "grasp_label_positive.zip": 3949367278,
        "part_mask.zip": 4793595253,
    },
    "grasp-anything": {
        "grasp_label_positive.zip": 2174104198,
        "image_part_aa": 34359738368,
        "image_part_ab": 30653099134,
        "mask.zip": 2211966302,
        "scene_description.zip": 343076702,
    },
}
bad = []
for sub, files in expected.items():
    for name, size in files.items():
        p = os.path.join("/home/fyh/data", sub, name)
        actual = os.path.getsize(p) if os.path.exists(p) else -1
        status = "OK" if actual == size else "MISMATCH"
        if actual != size:
            bad.append(p)
        print(f"[{status}] {sub}/{name}: {actual} / {size}")
if bad:
    print("INCOMPLETE:", bad)
    sys.exit(1)
print("ALL FILES VERIFIED OK")
PY