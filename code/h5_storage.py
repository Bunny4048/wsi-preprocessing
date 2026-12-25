# -*- coding: utf-8 -*-
"""
h5_storage.py —— 把 patch 的位置信息存成 HDF5（CLAM 兼容的 /coords），可选连像素一起存。

设计要点：
  - 判定来源仍是 whitelist.csv / blacklist.csv，h5 只是"坐标 + 可选像素"的载体，
    不能反过来用 h5 判断某个块该不该保留。
  - 默认只存坐标：一张切片约 N × 8 字节（9624 块 ≈ 77 KB），比存 PNG 省四个数量级。
  - 存像素时：/images 数据集，chunks=(1,h,w,3)，默认 gzip 压缩，体积与 PNG 量级相当。
  - 预留多中心：attrs 里留 `center`，默认 None。

目录结构（每个切片一个 .h5）：
    /coords   int32   (N, 2)      x,y 均为 level0 像素坐标（patch 左上角）
    /kept     uint8   (N,)        1=白名单，0=黑名单
    /ratio    float32 (N,)        组织占比（与 CSV 同源）
    /images   uint8   (N,h,w,3)   可选，仅 store_images=True
    attrs: slide_id / wsi_path / patch_size / level / n_patches / n_kept / n_discarded
           method / min_tissue_ratio / store_images / center

下游用法：
    from h5_storage import H5PatchDataset
    ds = H5PatchDataset('patches/test_128.h5', slide_path='wsi/test_128.tif')
    img = ds[0]                      # PIL.Image，按需取图（没有 /images 时回原切片读）

命令行（已有 patch 目录时单独建 h5）：
    python h5_storage.py --patch-dir ./data/patches/test_128 --wsi ./data/wsi/test_128.tif \
        --out ./data/patches/test_128.h5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import h5py
import numpy as np
from PIL import Image


# ------------------------------------------------------------------ 公共小工具
def parse_xy(filename: str) -> Optional[tuple]:
    """从 {切片名}_L{level}_{x}_{y}.png 里解析 level0 坐标。"""
    parts = Path(filename).stem.rsplit('_', 3)
    if len(parts) != 4:
        return None
    try:
        return int(parts[2]), int(parts[3])
    except ValueError:
        return None


def _norm_row(row) -> tuple:
    """名单行可能是 2 元组 (filename, ratio)，也可能是 coords_only 的
    5 元组 (filename, ratio, x, y, level)；统一成 (filename, ratio, xy|None)。"""
    fn, raw_ratio = row[0], row[1]
    if len(row) >= 4:
        return fn, raw_ratio, (int(row[2]), int(row[3]))
    return fn, raw_ratio, None


def _ratio_of(raw: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float('nan')          # 错误串（如 compute-failed）记为 NaN


def read_lists(patch_dir: Path):
    """读 patch_dir 下的白/黑名单 CSV，返回 (wl_rows, bl_rows)，行格式 (filename, ratio_raw)。"""
    out = []
    for name in ('whitelist.csv', 'blacklist.csv'):
        p = patch_dir / name
        rows: List[tuple] = []
        if p.exists():
            with open(p, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    key = 'tissue_ratio' if 'tissue_ratio' in r else 'tissue_ratio_or_error'
                    rows.append((r['filename'], r[key]))
        out.append(rows)
    return out[0], out[1]


# ------------------------------------------------------------------ 写入
def build_h5(
    out_path,
    slide_id: str,
    wsi_path: Optional[str],
    wl_rows: Iterable[tuple],
    bl_rows: Iterable[tuple],
    patch_size: int,
    level: int,
    method: str = 'combined',
    min_tissue_ratio: float = 0.5,
    store_images: bool = False,
    image_resolver: Optional[Callable[[str, bool], Image.Image]] = None,
    compression: str = 'gzip',
    compression_level: int = 4,
    center: Optional[str] = None,
) -> Path:
    """把白/黑名单写成 h5。白名单在前、黑名单在后，`kept` 数组标记归属。

    image_resolver(filename, kept) 返回 PIL.Image；store_images=True 时必须提供。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [(*_norm_row(r), 1) for r in wl_rows] + [(*_norm_row(r), 0) for r in bl_rows]
    coords, kept, ratio = [], [], []
    for fn, raw_ratio, xy, is_kept in rows:
        if xy is None:
            xy = parse_xy(fn)
        if xy is None:
            raise ValueError(f'无法从文件名解析坐标：{fn}')
        coords.append(xy)
        kept.append(is_kept)
        ratio.append(_ratio_of(raw_ratio))

    coords = np.asarray(coords, dtype=np.int32).reshape(-1, 2)
    kept = np.asarray(kept, dtype=np.uint8)
    ratio = np.asarray(ratio, dtype=np.float32)

    with h5py.File(out_path, 'w') as f:
        f.create_dataset('coords', data=coords, compression='gzip', compression_opts=1)
        f.create_dataset('kept', data=kept, compression='gzip', compression_opts=1)
        f.create_dataset('ratio', data=ratio, compression='gzip', compression_opts=1)

        if store_images:
            if image_resolver is None:
                raise ValueError('store_images=True 必须提供 image_resolver')
            imgs = np.empty((len(rows), patch_size, patch_size, 3), dtype=np.uint8)
            for i, (fn, _r, _xy, is_kept) in enumerate(rows):
                img = image_resolver(fn, bool(is_kept)).convert('RGB')
                if img.size != (patch_size, patch_size):
                    img = img.resize((patch_size, patch_size), Image.BILINEAR)
                imgs[i] = np.asarray(img, dtype=np.uint8)
            kw = {} if compression in (None, 'none') else {'compression': compression}
            if compression == 'gzip':
                kw['compression_opts'] = compression_level
            f.create_dataset('images', data=imgs,
                             chunks=(1, patch_size, patch_size, 3), **kw)

        f.attrs.update({
            'slide_id': slide_id,
            'wsi_path': str(wsi_path) if wsi_path else '',
            'patch_size': int(patch_size),
            'level': int(level),
            'n_patches': int(len(rows)),
            'n_kept': int(kept.sum()),
            'n_discarded': int(len(rows) - kept.sum()),
            'method': method,
            'min_tissue_ratio': float(min_tissue_ratio),
            'store_images': bool(store_images),
            'center': center if center is not None else '',
        })
    return out_path


# ------------------------------------------------------------------ 读取
class H5PatchDataset:
    """按索引取 patch 的轻量数据集。

    - h5 里有 /images：直接读数组，训练吞吐最高，不需要原切片。
    - 没有 /images：用坐标回原切片 read_region 取图（需要 slide_path）。
    """

    def __init__(self, h5_path, slide_path=None, only_kept: bool = False):
        self.h5_path = str(h5_path)
        self.slide_path = str(slide_path) if slide_path else None
        self._f = h5py.File(self.h5_path, 'r')
        self.attrs = dict(self._f.attrs)
        self.patch_size = int(self.attrs.get('patch_size', 0))
        self.level = int(self.attrs.get('level', 0))
        self.coords = self._f['coords'][:]
        self.kept = self._f['kept'][:]
        self.ratio = self._f['ratio'][:] if 'ratio' in self._f else None
        self.has_images = 'images' in self._f
        self._slide = None

        if only_kept:
            self.index = np.flatnonzero(self.kept == 1)
        else:
            self.index = np.arange(len(self.coords))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        idx = int(self.index[i])
        if self.has_images:
            return Image.fromarray(self._f['images'][idx], 'RGB')   # 只读需要的那一张
        if self._slide is None:
            if not self.slide_path:
                raise RuntimeError('h5 里没有 /images，必须提供 slide_path 才能取图')
            import openslide
            self._slide = openslide.OpenSlide(self.slide_path)
        x, y = (int(v) for v in self.coords[idx])
        return self._slide.read_region((x, y), self.level,
                                       (self.patch_size, self.patch_size)).convert('RGB')

    def close(self):
        if self._slide is not None:
            self._slide.close()
            self._slide = None
        if self._f:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------ CLI
def _default_resolver(patch_dir: Path, mode_hint: str = 'auto'):
    """从 patch 目录取图：优先 kept/discarded 子目录，否则平铺目录。"""
    def resolve(fn: str, kept: bool):
        for cand in ((patch_dir / ('kept' if kept else 'discarded') / fn),
                     (patch_dir / fn)):
            if cand.exists():
                return Image.open(cand)
        raise FileNotFoundError(f'找不到 patch 图像：{fn}')
    return resolve


def main(argv=None):
    ap = argparse.ArgumentParser(description='把 patch 名单 + 坐标写成 HDF5（CLAM 兼容 /coords）')
    ap.add_argument('--patch-dir', required=True, help='含 whitelist.csv/blacklist.csv 的切片目录')
    ap.add_argument('--wsi', default=None, help='原切片路径（仅记录到 attrs，可选）')
    ap.add_argument('--out', required=True, help='输出 .h5 路径')
    ap.add_argument('--patch-size', type=int, default=256)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--method', default='combined')
    ap.add_argument('--min-tissue-ratio', type=float, default=0.5)
    ap.add_argument('--store-images', action='store_true', help='连像素一起存（体积与 PNG 量级相当）')
    ap.add_argument('--compression', default='gzip', choices=['gzip', 'lzf', 'none'],
                    help='仅 store-images 时有意义；lzf 更快、gzip 更小')
    ap.add_argument('--center', default=None, help='多中心标识（预留）')
    a = ap.parse_args(argv)

    patch_dir = Path(a.patch_dir)
    wl, bl = read_lists(patch_dir)
    resolver = _default_resolver(patch_dir) if a.store_images else None
    comp = None if a.compression == 'none' else a.compression
    p = build_h5(a.out, slide_id=patch_dir.name, wsi_path=a.wsi, wl_rows=wl, bl_rows=bl,
                 patch_size=a.patch_size, level=a.level, method=a.method,
                 min_tissue_ratio=a.min_tissue_ratio, store_images=a.store_images,
                 image_resolver=resolver, compression=comp, center=a.center)
    size_kb = p.stat().st_size / 1024
    print(f'已写入 {p}  ({size_kb:.1f} KB)  '
          f'白名单 {len(wl)} / 黑名单 {len(bl)} / 存像素={a.store_images}')


if __name__ == '__main__':
    main()
