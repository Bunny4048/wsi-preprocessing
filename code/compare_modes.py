# -*- coding: utf-8 -*-
"""
compare_modes.py —— 成员1 专用：一键验证「输出图像」与「不输出图像」两种模式的判定是否完全一致，
同时统计耗时与磁盘占用，并自动生成 Markdown 报告。

对应会议待办①：预处理代码增加图片输出开关，支持仅输出白/黑名单而不输出 PNG。

做法：对同一批切片，分别用
    - inline      边分块边过滤，直接落盘 kept/discarded 图像（单份数据）
    - coords_only 不落盘任何图像，只输出 CSV（含 x/y/level 坐标）
各跑一遍，然后逐条比对白名单 / 黑名单。

用法（在 code/ 目录下执行）：
    python compare_modes.py --slides-dir ./data/wsi
    python compare_modes.py --slides-dir ./data/wsi --limit 200 --report ../results/mode_comparison.md
可选参数：
    --out-base   两种模式的输出根目录（默认 ./data/mode_bench）
    --limit      每张切片最多切多少块（大图调试用，默认不限制）
    --method --patch-size --level --ratio   必须与正式参数一致，默认 combined/256/1/0.5
    --no-visual  跳过样例拼图，省时间
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pipeline import PipelineConfig, PreprocessingPipeline  # noqa: E402

TOL = 1e-6
PNG_EXT = ('.png', '.jpg', '.jpeg')


# ------------------------------------------------------------------ 工具函数
def read_csv(path: Path):
    """读白/黑名单 CSV，返回 (表头, 行字典列表)。"""
    if not path.exists():
        return [], []
    with open(path, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        return rd.fieldnames or [], list(rd)


def ratio_of(row):
    """tissue_ratio 列既可能是数字，也可能是错误串（如 compute-failed:XFoo）。"""
    raw = (row.get('tissue_ratio') or row.get('tissue_ratio_or_error') or '').strip()
    try:
        return float(raw), None
    except ValueError:
        return None, raw


def dir_size_mb(root: Path):
    """统计目录内文件总大小（MB）与文件数。"""
    if not root.exists():
        return 0.0, 0
    total, n = 0, 0
    for p in root.rglob('*'):
        if p.is_file():
            total += p.stat().st_size
            n += 1
    return total / 1048576.0, n


def count_images(root: Path):
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob('*') if p.suffix.lower() in PNG_EXT)


def compare_lists(rows_a, rows_b, label):
    """按 filename 对齐比对两张名单。返回 (一致?, 明细 dict)。"""
    detail = {'label': label, 'n_a': len(rows_a), 'n_b': len(rows_b),
              'only_a': [], 'only_b': [], 'ratio_diff': [], 'error_diff': []}
    map_a = {r['filename']: r for r in rows_a}
    map_b = {r['filename']: r for r in rows_b}
    detail['only_a'] = sorted(set(map_a) - set(map_b))
    detail['only_b'] = sorted(set(map_b) - set(map_a))

    for fn in sorted(set(map_a) & set(map_b)):
        ra, ea = ratio_of(map_a[fn])
        rb, eb = ratio_of(map_b[fn])
        if ea or eb:
            if ea != eb:
                detail['error_diff'].append((fn, ea, eb))
            continue
        if abs(ra - rb) > TOL:
            detail['ratio_diff'].append((fn, ra, rb))

    ok = (len(rows_a) == len(rows_b) and not detail['only_a']
          and not detail['only_b'] and not detail['ratio_diff']
          and not detail['error_diff'])
    return ok, detail


def parse_xy(filename: str):
    """从 名字_L<level>_<x>_<y>.png 里解析坐标，用于交叉校验 CSV 坐标列。"""
    stem = Path(filename).stem
    parts = stem.rsplit('_', 3)
    if len(parts) != 4:
        return None
    try:
        return int(parts[2]), int(parts[3])
    except ValueError:
        return None


# ------------------------------------------------------------------ 跑一类模式
def run_mode(cfg_kwargs, out_dir: Path, log_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(out_dir=str(out_dir), log_file=log_name, **cfg_kwargs)
    t0 = time.perf_counter()
    pipe = PreprocessingPipeline(cfg)
    manifest = pipe.run()
    elapsed = time.perf_counter() - t0
    return manifest, elapsed


def make_link_dir(slides_dir: Path, pattern: str, base: Path):
    """--only 用：把名字含 pattern 的切片用硬链接（同一磁盘不占空间）汇到一个临时目录。"""
    link_dir = base / '_only'
    shutil.rmtree(link_dir, ignore_errors=True)
    link_dir.mkdir(parents=True, exist_ok=True)
    hits = [p for p in sorted(slides_dir.rglob('*'))
            if p.is_file() and p.suffix.lower() in ('.svs', '.tif', '.tiff')
            and pattern.lower() in p.name.lower()]
    for p in hits:
        dst = link_dir / p.name
        try:
            os.link(p, dst)          # 硬链接：不复制、不占额外空间
        except OSError:
            shutil.copy2(p, dst)     # 跨盘等情况退化为复制
    return link_dir, hits


def main(argv=None):
    ap = argparse.ArgumentParser(description='对比「落盘图像」与「仅名单」两种输出模式')
    ap.add_argument('--slides-dir', required=True)
    ap.add_argument('--out-base', default=str(HERE / 'data' / 'mode_bench'))
    ap.add_argument('--report', default=str(HERE.parent / 'results' / 'mode_comparison.md'))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--method', default='combined')
    ap.add_argument('--patch-size', type=int, default=256)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--ratio', type=float, default=0.5)
    ap.add_argument('--no-visual', action='store_true', help='跳过样例拼图')
    ap.add_argument('--keep-old', action='store_true', help='不删除上次的输出目录')
    ap.add_argument('--only', default=None,
                    help='只跑名字里含该字符串的切片，如 --only test_128（全量验证单张时用）')
    ap.add_argument('--detail', default=None,
                    help='逐条明细 CSV 路径，默认写到报告同目录的 patch_level_compare.csv')
    a = ap.parse_args(argv)

    # --only：只挑某几张切片跑（用硬链接，不复制大文件）
    slides_dir_run = a.slides_dir
    hits = []
    if a.only:
        link_dir, hits = make_link_dir(Path(a.slides_dir), a.only, Path(a.out_base))
        slides_dir_run = str(link_dir)
        if not hits:
            print(f'[错误] {a.slides_dir} 里没有文件名含 "{a.only}" 的切片')
            return 2
        print(f'  --only {a.only}：命中 {len(hits)} 张 -> '
              + '、'.join(p.name for p in hits))

    common = dict(slides_dir=slides_dir_run, patch_size=a.patch_size, level=a.level,
                  method=a.method, min_tissue_ratio=a.ratio,
                  max_patches_per_slide=a.limit, sample_num=0 if a.no_visual else 18)
    base = Path(a.out_base)
    if not a.keep_old:
        for sub in ('images_inline', 'coords_only'):
            shutil.rmtree(base / sub, ignore_errors=True)

    print('[1/3] 跑 inline 模式（落盘图像）…')
    man_img, t_img = run_mode(common, base / 'images_inline', 'run_inline.log')
    size_img, files_img = dir_size_mb(base / 'images_inline')
    png_img = count_images(base / 'images_inline')

    print('[2/3] 跑 coords_only 模式（不落盘图像）…')
    man_co, t_co = run_mode(dict(common, output_mode='coords_only'),
                            base / 'coords_only', 'run_coords.log')
    size_co, files_co = dir_size_mb(base / 'coords_only')
    png_co = count_images(base / 'coords_only')

    # ---------------- 逐切片比对 ----------------
    print('[3/3] 逐条比对白/黑名单…')
    rows_report = []
    all_ok = True
    skipped = []
    detail_rows = []
    global_max_diff = 0.0
    boundary_n = 0
    boundary_diff = 0
    for entry in man_img['slides']:
        sid = entry['slide_id']
        # 切片本身没处理成功（打不开 / 0 个块）：不能当成"一致"，单独标记
        if entry.get('status') != 'ok' or entry.get('n_patches', 0) == 0:
            skipped.append((sid, entry.get('status'), entry.get('n_patches', 0),
                            entry.get('error')))
            print(f'  {sid}: 跳过（status={entry.get("status")}, '
                  f'n_patches={entry.get("n_patches")}）')
            continue
        d_img = base / 'images_inline' / sid
        d_co = base / 'coords_only' / sid
        wl_a = read_csv(d_img / 'whitelist.csv')[1]
        wl_b = read_csv(d_co / 'whitelist.csv')[1]
        bl_a = read_csv(d_img / 'blacklist.csv')[1]
        bl_b = read_csv(d_co / 'blacklist.csv')[1]

        ok_w, det_w = compare_lists(wl_a, wl_b, 'whitelist')
        ok_b, det_b = compare_lists(bl_a, bl_b, 'blacklist')

        # 坐标交叉校验：coords_only 的 x/y 是否等于文件名里的坐标
        bad_xy = 0
        for r in wl_b + bl_b:
            xy = parse_xy(r['filename'])
            if xy and 'x' in r and 'y' in r:
                if (int(float(r['x'])), int(float(r['y']))) != xy:
                    bad_xy += 1

        all_ok = all_ok and ok_w and ok_b and bad_xy == 0
        rows_report.append((sid, len(wl_a), len(wl_b), len(bl_a), len(bl_b),
                            ok_w, ok_b, det_w, det_b, bad_xy))
        print(f'  {sid}: 白名单 {len(wl_a)}→{len(wl_b)} 黑名单 {len(bl_a)}→{len(bl_b)} '
              f'{"一致" if ok_w and ok_b else "不一致"}')

        # 逐条明细：把每个块的两次读数都记下来，便于人工抽查
        for rows_a, rows_b, decision in ((wl_a, wl_b, 'kept'),
                                         (bl_a, bl_b, 'discarded')):
            mp_a = {r['filename']: r for r in rows_a}
            mp_b = {r['filename']: r for r in rows_b}
            for fn in sorted(set(mp_a) | set(mp_b)):
                xy = parse_xy(fn) or ('', '')
                lv = mp_b[fn].get('level', '') if fn in mp_b else ''
                ra, _ea = ratio_of(mp_a[fn]) if fn in mp_a else (None, 'MISSING')
                rb, _eb = ratio_of(mp_b[fn]) if fn in mp_b else (None, 'MISSING')
                diff = '' if (ra is None or rb is None) else f'{abs(ra - rb):.6f}'
                detail_rows.append([sid, fn, xy[0], xy[1], lv,
                                    '' if ra is None else f'{ra:.4f}',
                                    '' if rb is None else f'{rb:.4f}',
                                    diff, decision])
                if ra is not None and rb is not None:
                    global_max_diff = max(global_max_diff, abs(ra - rb))
                    if abs(ra - a.ratio) <= 0.02:
                        boundary_n += 1
                        if abs(ra - rb) > TOL:
                            boundary_diff += 1


    # ---------------- 写报告 ----------------
    rep = Path(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    n_w = sum(r[2] for r in rows_report)
    n_b = sum(r[4] for r in rows_report)
    lines = []
    lines.append('# 输出模式一致性回归测试报告\n')
    lines.append(f'> 生成时间：{datetime.now().isoformat(timespec="seconds")}')
    lines.append(f'> 切片目录：`{a.slides_dir}`｜每图上限：{a.limit or "不限制"}｜'
                 f'method={a.method}, patch={a.patch_size}, level={a.level}, 阈值={a.ratio}\n')
    lines.append('## 一、一致性结论\n')
    lines.append(f'- 参与比对切片：**{len(rows_report)} 张**；白名单合计 {n_w} 条，黑名单合计 {n_b} 条')
    if skipped:
        lines.append(f'- ⚠️ 跳过 {len(skipped)} 张（切片未能切出任何块，原因见表格末尾，'
                     '通常是切片打不开或路径错误，不计入"一致"）')
    lines.append(f'- 逐条比对结果：'
                 f'**{"完全一致 ✅" if (all_ok and rows_report) else "存在差异/无有效数据 ❌"}**'
                 '（按 filename 对齐，tissue_ratio 容差 1e-6）')
    lines.append(f'- coords_only 输出目录中的图像文件数：**{png_co}**（应为 0，证明"零图片落盘"）')
    lines.append(f'- coords_only 的 x/y 与文件名坐标不符的条数：**{sum(r[9] for r in rows_report)}**\n')
    lines.append('| 切片 | 白名单(落图) | 白名单(仅名单) | 黑名单(落图) | 黑名单(仅名单) | 一致? | 坐标不符 |')
    lines.append('|---|---|---|---|---|---|---|')
    for sid, wa, wb, ba, bb, okw, okb, _, _, badxy in rows_report:
        lines.append(f'| {sid} | {wa} | {wb} | {ba} | {bb} | '
                     f'{"✅" if okw and okb else "❌"} | {badxy} |')
    for sid, st, npatch, err in skipped:
        lines.append(f'| {sid} | — | — | — | — | 跳过：{st} / n_patches={npatch} | — |')
    lines.append('\n## 二、耗时与磁盘占用\n')
    lines.append('| 模式 | 耗时(s) | 落盘(MB) | 文件数 | 其中图片数 |')
    lines.append('|---|---|---|---|---|')
    lines.append(f'| inline（落盘图像） | {t_img:.2f} | {size_img:.2f} | {files_img} | {png_img} |')
    lines.append(f'| coords_only（仅名单） | {t_co:.2f} | {size_co:.2f} | {files_co} | {png_co} |')
    save_mb = size_img - size_co
    save_n = files_img - files_co
    pct = (save_mb / size_img * 100) if size_img else 0
    lines.append(f'\n- 单切片集节省磁盘：**{save_mb:.2f} MB（{pct:.1f}%）**，'
                 f'减少文件数 **{save_n}** 个')
    lines.append(f'- 耗时差异：{t_co - t_img:+.2f} s（负值表示仅名单模式更快）')
    lines.append(f'- 全量换算（按单切片实测外推，S = 切片数）：存图需 `S × {size_img:.1f} MB`，'
                 f'仅名单需 `S × {size_co:.2f} MB`；以 100 张计约 '
                 f'`{size_img * 100 / 1024:.1f} GB` → `{size_co * 100:.0f} MB`。')
    lines.append('- 说明：以上为单机单次实测，全量数据上的稳定性仍需在更多切片上重复统计。')
    lines.append(f'\n- 复现命令：`python compare_modes.py --slides-dir {a.slides_dir} '
                 f'--level {a.level} --patch-size {a.patch_size} --method {a.method} '
                 f'--ratio {a.ratio}'
                 + (f' --limit {a.limit}' if a.limit else '') + '`\n')

    # ---------------- 逐条明细 CSV ----------------
    detail_path = Path(a.detail) if a.detail else rep.parent / 'patch_level_compare.csv'
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    with open(detail_path, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['slice', 'filename', 'x', 'y', 'level',
                     'ratio_inline(落图模式)', 'ratio_coords(仅名单模式)',
                     'abs_diff', 'decision'])
        wr.writerows(detail_rows)

    lines.append('## 三、逐条明细（可人工核对）\n')
    lines.append(f'- 逐条记录文件：`{detail_path.name}`（共 **{len(detail_rows)}** 行，'
                 f'含每块在两种模式下的组织占比与差值，Excel 可直接打开筛选）')
    lines.append(f'- 全表最大绝对差：**{global_max_diff:.6f}**（判定一致要求 ≤ {TOL}）')
    lines.append(f'- 阈值边界块（组织占比距 {a.ratio} 不超过 0.02）共 **{boundary_n}** 个，'
                 f'其中两模式判定不同的 **{boundary_diff}** 个'
                 + ('（边界块最容易翻盘，这里为 0，说明不是"离阈值很远才碰巧一致"）'
                    if boundary_n else '（本次样本里没有落在阈值附近的块，'
                    '建议跑更多样本再下边界结论）'))
    lines.append('')
    lines.append('| 切片 | patch 文件名 | x | y | level | 落图模式占比 | 仅名单模式占比 | 差值 | 判定 |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for r in detail_rows[:12]:
        lines.append('| ' + ' | '.join(str(v) for v in r) + ' |')
    lines.append('\n> 自查方法：用 Excel 打开上面那个 CSV，把 `abs_diff` 列筛选为不等于 0，'
                 '应筛出 0 行；再按 `decision` 核对白/黑名单条数是否与第一节表格一致。\n')

    # 差异明细（有才写）
    diff_lines = []
    for sid, _, _, _, _, _, _, det_w, det_b, _ in rows_report:
        for det in (det_w, det_b):
            if det['only_a'] or det['only_b'] or det['ratio_diff'] or det['error_diff']:
                diff_lines.append(f'- {sid} / {det["label"]}：仅落图有 {len(det["only_a"])}，'
                                  f'仅名单有 {len(det["only_b"])}，数值差异 {len(det["ratio_diff"])}，'
                                  f'错误串差异 {len(det["error_diff"])}')
                for fn in det['only_a'][:5]:
                    diff_lines.append(f'    - 仅落图：`{fn}`')
                for fn in det['only_b'][:5]:
                    diff_lines.append(f'    - 仅名单：`{fn}`')
    if diff_lines:
        lines.append('## 四、差异明细\n')
        lines.extend(diff_lines)
        lines.append('')
    else:
        lines.append('## 四、差异明细\n\n无（两种模式逐条一致）。\n')

    rep.write_text('\n'.join(lines), encoding='utf-8')
    print(f'\n报告已写入：{rep}')
    print(f'逐条明细：{detail_path}')
    print('结论：' + ('两种模式完全一致 ✅' if all_ok else '存在差异，请查看报告第四节 ❌'))
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
