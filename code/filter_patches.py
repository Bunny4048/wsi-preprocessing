import os
import csv
import shutil
import random
from PIL import Image
import numpy as np


# 方法 1：灰度阈值（旧版，保留作 baseline）
def compute_tissue_ratio_gray(pil_img, white_threshold=230):
    """灰度阈值法：亮度小于 white_threshold 视为组织像素。"""
    arr = np.asarray(pil_img.convert('L'), dtype=np.uint8)
    if arr.size == 0:
        return 0.0
    return float(np.sum(arr < white_threshold)) / float(arr.size)


# 方法 2：Otsu 大津法（自动找阈值）
def _otsu_threshold(gray_uint8):
    """256-bin 直方图 + Otsu 最小化类内方差，返回阈值 t。"""
    hist = np.bincount(gray_uint8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0
    hist /= total
    csum = np.cumsum(hist)
    mgray = np.sum(np.arange(256) * hist)
    mcum = np.cumsum(np.arange(256) * hist)
    denom = csum * (1.0 - csum)
    with np.errstate(divide='ignore', invalid='ignore'):
        between = np.where(denom > 0, (mgray * csum - mcum) ** 2 / denom, 0.0)
    return int(np.argmax(between))


def compute_tissue_ratio_otsu(pil_img):
    """
    Otsu 大津法：对灰度图自动求二值化阈值，前景占比即组织占比。
    适用于染色差异较大的病理图像（阈值自适应，不依赖硬编码的 230）。
    """
    gray = np.asarray(pil_img.convert('L'), dtype=np.uint8)
    if gray.size == 0:
        return 0.0
    t = _otsu_threshold(gray)
    # 组织通常较暗：前景 = 像素 < t
    return float(np.sum(gray < t)) / float(gray.size)


# 方法 3：HSV 颜色阈值（H&E 染色）
def compute_tissue_ratio_color(pil_img,
                               s_min=0.05,
                               s_max=0.99,
                               v_min=0.10,
                               v_max=0.88):
    """
    HSV 颜色阈值法：
      亮白背景 → 高 V + 低 S（饱和度接近 0）
      H&E 染色组织（粉红胞浆、紫蓝核）→ 中 V + 明显 S
    参数（值域归一化为 0~1）：
      s_min,s_max：饱和度范围；低于 s_min 视为去染色/灰尘/空白
      v_min,v_max：明度范围；高于 v_max 视为亮白背景，低于 v_min 视为黑边/划痕
    满足 s ∈ [s_min,s_max] 且 v ∈ [v_min,v_max] 的像素判为组织。
    """
    hsv = np.asarray(pil_img.convert('HSV'), dtype=np.uint8).astype(np.float32)
    if hsv.size == 0:
        return 0.0
    S = hsv[..., 1] / 255.0
    V = hsv[..., 2] / 255.0
    tissue = (S >= s_min) & (S <= s_max) & (V >= v_min) & (V <= v_max)
    return float(np.sum(tissue)) / float(tissue.size)


# 根据 method 返回组织占比
def compute_tissue_ratio(pil_img, method='combined', **kwargs):
    """
    method: 'gray' | 'otsu' | 'color' | 'combined'
      - combined：取 otsu 与 color 的均值，兼顾结构染色与亮度自适应
    """
    if method == 'gray':
        return compute_tissue_ratio_gray(pil_img,
                                         white_threshold=kwargs.get('white_threshold', 230))
    if method == 'otsu':
        return compute_tissue_ratio_otsu(pil_img)
    if method == 'color':
        return compute_tissue_ratio_color(pil_img,
                                          s_min=kwargs.get('s_min', 0.05),
                                          s_max=kwargs.get('s_max', 0.99),
                                          v_min=kwargs.get('v_min', 0.10),
                                          v_max=kwargs.get('v_max', 0.88))
    if method == 'combined':
        o = compute_tissue_ratio_otsu(pil_img)
        c = compute_tissue_ratio_color(pil_img,
                                       s_min=kwargs.get('s_min', 0.05),
                                       s_max=kwargs.get('s_max', 0.99),
                                       v_min=kwargs.get('v_min', 0.10),
                                       v_max=kwargs.get('v_max', 0.88))
        return (o + c) / 2.0
    raise ValueError(f'unknown method: {method}')

# Patch 筛选（新增 method / HSV 参数）
def filter_patches(
    input_dir,
    keep_dir=None,
    discard_dir=None,
    min_tissue_ratio=0.5,
    white_threshold=230,    # 仅 method='gray' 用
    whitelist_path=None,
    blacklist_path=None,
    method='combined',
    s_min=0.05, s_max=0.99, v_min=0.10, v_max=0.88,  # HSV 颜色参数
    verbose=False,
):
    os.makedirs(input_dir, exist_ok=True)
    if keep_dir:
        os.makedirs(keep_dir, exist_ok=True)
    if discard_dir:
        os.makedirs(discard_dir, exist_ok=True)

    whitelist = []
    blacklist = []

    files = sorted(f for f in os.listdir(input_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg')))

    if verbose:
        print(f'[filter] method={method} min_tissue_ratio={min_tissue_ratio} '
              f'files={len(files)}')

    for fname in files:
        src = os.path.join(input_dir, fname)
        try:
            img = Image.open(src)
        except Exception as e:
            blacklist.append((fname, f'open-failed:{type(e).__name__}'))
            continue

        try:
            ratio = compute_tissue_ratio(
                img, method=method,
                white_threshold=white_threshold,
                s_min=s_min, s_max=s_max, v_min=v_min, v_max=v_max)
        except Exception as e:
            blacklist.append((fname, f'compute-failed:{type(e).__name__}'))
            continue

        if ratio >= min_tissue_ratio:
            whitelist.append((fname, ratio))
            if keep_dir:
                shutil.copy2(src, os.path.join(keep_dir, fname))
        else:
            blacklist.append((fname, ratio))
            if discard_dir:
                shutil.copy2(src, os.path.join(discard_dir, fname))

    if whitelist_path:
        with open(whitelist_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'tissue_ratio'])
            for name, r in whitelist:
                writer.writerow([name, f'{r:.4f}'])

    if blacklist_path:
        with open(blacklist_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'tissue_ratio_or_error'])
            for name, r in blacklist:
                writer.writerow([name, f'{r}' if isinstance(r, float) else str(r)])

    if verbose:
        print(f'[filter] kept={len(whitelist)} discarded={len(blacklist)}')
    return whitelist, blacklist


# 样例可视化
def sample_visualization(keep_dir, discard_dir, out_path,
                         n=12, thumb_size=(128, 128), seed=42,
                         kept_files=None, discarded_files=None):
    """生成 kept/discarded 混合抽样拼图。

    kept_files/discarded_files 提供时直接使用文件列表（save_all 平铺目录模式）；
    否则从 keep_dir/discard_dir 目录扫描图像文件。
    """
    if kept_files is None:
        kept = []
        if keep_dir and os.path.exists(keep_dir):
            kept = [os.path.join(keep_dir, f) for f in os.listdir(keep_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    else:
        kept = list(kept_files)
    if discarded_files is None:
        discarded = []
        if discard_dir and os.path.exists(discard_dir):
            discarded = [os.path.join(discard_dir, f) for f in os.listdir(discard_dir)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    else:
        discarded = list(discarded_files)

    rng = random.Random(seed)
    samples = []
    k = n // 2
    if kept:
        samples += rng.sample(kept, min(k, len(kept)))
    if discarded:
        need = n - len(samples)
        samples += rng.sample(discarded, min(need, len(discarded)))

    if not samples:
        return None

    cols = min(6, len(samples))
    rows = (len(samples) + cols - 1) // cols

    canvas = Image.new('RGB',
                       (cols * thumb_size[0], rows * thumb_size[1]),
                       (255, 255, 255))

    for idx, p in enumerate(samples):
        try:
            img = Image.open(p).convert('RGB')
            img.thumbnail(thumb_size)
            x = (idx % cols) * thumb_size[0]
            y = (idx // cols) * thumb_size[1]
            canvas.paste(img, (x, y))
        except Exception:
            continue

    canvas.save(out_path)
    return out_path


# 命令行入口
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Filter patches by tissue ratio and generate whitelist/blacklist. '
                    'Supports Otsu / HSV-color / combined methods (D 同学实现).',
    )
    parser.add_argument('input_dir')
    parser.add_argument('--keep-dir', default='kept_patches')
    parser.add_argument('--discard-dir', default='discarded_patches')
    parser.add_argument('--min-ratio', type=float, default=0.5,
                        help='组织占比阈值，>= 则保留（默认 0.5）')
    parser.add_argument('--white-threshold', type=int, default=230,
                        help='method=gray 时使用的亮度阈值')
    parser.add_argument('--method', default='combined',
                        choices=['gray', 'otsu', 'color', 'combined'],
                        help='组织检测方法')
    parser.add_argument('--s-min', type=float, default=0.05)
    parser.add_argument('--s-max', type=float, default=0.99)
    parser.add_argument('--v-min', type=float, default=0.10)
    parser.add_argument('--v-max', type=float, default=0.88)
    parser.add_argument('--whitelist', default='whitelist.csv')
    parser.add_argument('--blacklist', default='blacklist.csv')
    parser.add_argument('--sample-out', default='sample_visual.png')
    parser.add_argument('--sample-num', type=int, default=12)
    parser.add_argument('--verbose', action='store_true')

    args = parser.parse_args()

    wl, bl = filter_patches(
        args.input_dir,
        keep_dir=args.keep_dir,
        discard_dir=args.discard_dir,
        min_tissue_ratio=args.min_ratio,
        white_threshold=args.white_threshold,
        whitelist_path=args.whitelist,
        blacklist_path=args.blacklist,
        method=args.method,
        s_min=args.s_min, s_max=args.s_max,
        v_min=args.v_min, v_max=args.v_max,
        verbose=args.verbose,
    )

    print(f'kept: {len(wl)}, discarded: {len(bl)}')

    sample_path = sample_visualization(args.keep_dir, args.discard_dir,
                                       args.sample_out, n=args.sample_num)
    if sample_path:
        print(f'Sample visualization saved to: {sample_path}')
    else:
        print('No samples generated')
