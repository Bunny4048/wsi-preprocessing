# -*- coding: utf-8 -*-
"""rebuild_detail.py —— 不重跑流水线，直接用已有的两种模式输出重建逐条明细表。

用途：明细表被误覆盖、或想换一份报告模板时，直接重算，几分钟都不用等。

用法（在 code/ 目录下）：
    python rebuild_detail.py --out-base ./data/mode_bench --out ../results/patch_level_compare.csv
"""
import argparse
import csv
from pathlib import Path

TOL = 1e-6


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ratio_of(row):
    raw = (row.get('tissue_ratio') or '').strip()
    try:
        return float(raw)
    except ValueError:
        return None


def parse_xy(fn):
    parts = Path(fn).stem.rsplit('_', 3)
    if len(parts) != 4:
        return '', ''
    return parts[2], parts[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-base', default='./data/mode_bench')
    ap.add_argument('--out', default='../results/patch_level_compare.csv')
    ap.add_argument('--ratio', type=float, default=0.5)
    a = ap.parse_args()

    base = Path(a.out_base)
    slides = sorted(p.name for p in (base / 'images_inline').iterdir() if p.is_dir())
    rows = []
    for sid in slides:
        for label, decision in (('whitelist', 'kept'), ('blacklist', 'discarded')):
            ra_rows = read_csv(base / 'images_inline' / sid / f'{label}.csv')
            rb_rows = read_csv(base / 'coords_only' / sid / f'{label}.csv')
            mp_a = {r['filename']: r for r in ra_rows}
            mp_b = {r['filename']: r for r in rb_rows}
            for fn in sorted(set(mp_a) | set(mp_b)):
                x, y = parse_xy(fn)
                lv = mp_b[fn].get('level', '') if fn in mp_b else ''
                ra = ratio_of(mp_a[fn]) if fn in mp_a else None
                rb = ratio_of(mp_b[fn]) if fn in mp_b else None
                diff = '' if (ra is None or rb is None) else f'{abs(ra - rb):.6f}'
                rows.append([sid, fn, x, y, lv,
                             '' if ra is None else f'{ra:.4f}',
                             '' if rb is None else f'{rb:.4f}',
                             diff, decision])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['slice', 'filename', 'x', 'y', 'level',
                     'ratio_inline(落图模式)', 'ratio_coords(仅名单模式)',
                     'abs_diff', 'decision'])
        wr.writerows(rows)

    diffs = [float(r[7]) for r in rows if r[7]]
    boundary = [r for r in rows if r[5] and abs(float(r[5]) - a.ratio) <= 0.02]
    b_diff = [r for r in boundary if r[7] and float(r[7]) > TOL]
    print(f'明细行数 = {len(rows)}')
    print(f'最大绝对差 = {max(diffs) if diffs else 0:.6f}')
    print(f'边界块 = {len(boundary)}，其中判定不同 = {len(b_diff)}')
    print(f'白名单 = {sum(1 for r in rows if r[8] == "kept")}，'
          f'黑名单 = {sum(1 for r in rows if r[8] == "discarded")}')
    print(f'已写入：{out}')


if __name__ == '__main__':
    main()
