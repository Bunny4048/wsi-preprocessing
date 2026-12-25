# -*- coding: utf-8 -*-
"""
verify_h5.py —— 校验 h5 产物是否正确、能否复现。

三件事：
  1. 结构检查：/coords、/kept 存在，长度一致，attrs 字段齐全；
  2. 名单对齐：h5 里的坐标还原成文件名后，与同目录 whitelist.csv / blacklist.csv 逐条比对；
  3. 像素抽查：h5 存了 /images 时，随机抽 N 个坐标回原切片重读，与 h5 里的像素比对。

用法：
    python verify_h5.py --patch-dir ./data/patches/test_128 \
        --h5 ./data/patches/test_128/test_128.h5 \
        --wsi ./data/wsi/test_128.tif --samples 100
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import h5py
import numpy as np

from h5_storage import H5PatchDataset, parse_xy


def read_csv_names(patch_dir: Path, name: str) -> set:
    p = patch_dir / name
    if not p.exists():
        return set()
    with open(p, newline='', encoding='utf-8') as f:
        return {r['filename'] for r in csv.DictReader(f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description='校验 h5 产物')
    ap.add_argument('--patch-dir', required=True, help='含 whitelist.csv/blacklist.csv 的目录')
    ap.add_argument('--h5', required=True)
    ap.add_argument('--wsi', default=None, help='存像素校验/无图像取图时需要')
    ap.add_argument('--samples', type=int, default=100, help='像素抽查个数')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args(argv)

    patch_dir = Path(a.patch_dir)
    h5_path = Path(a.h5)
    ok = True

    # ---------- 1. 结构 ----------
    with h5py.File(h5_path, 'r') as f:
        keys = list(f.keys())
        need_attrs = ['slide_id', 'patch_size', 'level', 'n_patches', 'n_kept',
                      'n_discarded', 'method', 'min_tissue_ratio', 'store_images']
        missing = [k for k in need_attrs if k not in f.attrs]
        print(f'[结构] 数据集={keys}  属性缺失={missing or "无"}')
        if missing:
            ok = False
        n = int(f.attrs.get('n_patches', -1))
        if 'coords' in f:
            shape = f['coords'].shape
            print(f'[结构] /coords shape={shape}（应 (N,2)）  /kept len={len(f["kept"]) if "kept" in f else "-"}')
            if len(shape) != 2 or shape[1] != 2 or len(f['kept']) != shape[0]:
                ok = False
            if int(np.sum(f['kept'][:])) != int(f.attrs.get('n_kept', -1)):
                print(f'[结构] kept 求和与 attrs.n_kept 不一致：'
                      f'{int(np.sum(f["kept"][:]))} vs {f.attrs.get("n_kept")}')
                ok = False
        else:
            print('[结构] 没有 /coords')
            ok = False

    # ---------- 2. 名单对齐 ----------
    slide_id = h5_path.stem
    with H5PatchDataset(h5_path, only_kept=False) as ds:
        from_coords_kept, from_coords_bl = set(), set()
        for i in range(len(ds)):
            x, y = (int(v) for v in ds.coords[i])
            fn = f'{slide_id}_L{ds.level}_{x}_{y}.png'
            (from_coords_kept if ds.kept[i] == 1 else from_coords_bl).add(fn)
        lvl = ds.level
        ps = ds.patch_size

    wl_exists = (patch_dir / 'whitelist.csv').exists()
    bl_exists = (patch_dir / 'blacklist.csv').exists()
    wl_csv = read_csv_names(patch_dir, 'whitelist.csv')
    bl_csv = read_csv_names(patch_dir, 'blacklist.csv')
    # 名单里的文件名可能是别的 level 写法，这里统一按坐标比对；同时对文件名直接比
    # 文件存在但 0 行（例如前 200 块全是背景）属于合法情况，差集应为 0 而不是 -1
    d_wl = len(from_coords_kept ^ wl_csv) if wl_exists else -1
    d_bl = len(from_coords_bl ^ bl_csv) if bl_exists else -1
    print(f'[名单] h5 白={len(from_coords_kept)} 黑={len(from_coords_bl)}  '
          f'CSV 白={len(wl_csv)} 黑={len(bl_csv)}  差集(白)={d_wl} 差集(黑)={d_bl}')
    if d_wl not in (0, -1) or d_bl not in (0, -1):
        ok = False
    for name, exists in (('whitelist.csv', wl_exists), ('blacklist.csv', bl_exists)):
        if not exists:
            print(f'[名单] 未找到 {name}，跳过这一项（文件名↔坐标自洽性仍按结构校验）')

    # ---------- 3. 像素抽查 ----------
    if 'images' in h5py.File(h5_path, 'r'):
        if not a.wsi:
            print('[像素] h5 含 /images，但未给 --wsi，跳过回读比对')
        else:
            import openslide
            rnd = random.Random(a.seed)
            with H5PatchDataset(h5_path) as ds:
                idx = rnd.sample(range(len(ds)), min(a.samples, len(ds)))
                sl = openslide.OpenSlide(a.wsi)
                max_diffs, exact = 0, 0
                for i in idx:
                    x, y = (int(v) for v in ds.coords[i])
                    ref = np.asarray(sl.read_region((x, y), lvl, (ps, ps)).convert('RGB'))
                    got = ds._f['images'][i]
                    d = int(np.abs(ref.astype(np.int16) - got.astype(np.int16)).max())
                    max_diffs = max(max_diffs, d)
                    exact += (d == 0)
                sl.close()
            print(f'[像素] 抽查 {len(idx)} 个，完全一致 {exact}/{len(idx)}，最大通道差 {max_diffs}')
            if max_diffs > 2:      # 允许极小的取整/压缩误差
                ok = False
    else:
        print('[像素] h5 不含 /images（只存坐标版），像素比对不适用')

    print('\n结论：', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
