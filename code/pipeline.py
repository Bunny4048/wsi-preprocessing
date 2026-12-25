# -*- coding: utf-8 -*-
"""
pipeline.py — 病理图像预处理端到端流水线（女生 E 集成整合）

职责：
  1. 统一代码风格：函数签名、异常处理、日志（logging 模块）
  2. 串联 A→B→C→D 四位同学的工作：
       A 数据集组织  → 切片目录扫描
       B 切片读取    → SlideReader 封装
       C 图像切块    → patching.create_patches
       D 背景去除    → filter_patches.filter_patches
  3. 对接男生组下游：产出 manifest.json（patch 清单 + 白名单 + 参数），可被特征提取/分类阶段直接读取

设计原则：
  - 单一职责：每个 _stage_* 只做一件事，失败抛 PipelineError，不静默吞掉
  - 可复现：所有参数写入 manifest，随机种子固定
  - 可观测：每步用 logging 记录，失败用 logging.exception 保留堆栈
"""
from __future__ import annotations

import os
import sys
import csv
import json
import logging
import traceback
from dataclasses import dataclass, asdict, field
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

import numpy as np

# ============================================================
# 模块路径引导（所有代码位于同一目录）
# ============================================================
HERE = Path(__file__).resolve().parent
# 确保当前目录在 sys.path 中，以便正确导入同级模块
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# 延迟导入：让 import 失败时给出可读错误而非 NameError
try:
    from slide_reader import SlideReader          # B 同学
except Exception as e:
    SlideReader = None
    _SLIDE_READER_ERR = e

try:
    from patching import create_patches           # C 同学
except Exception as e:
    create_patches = None
    _PATCHING_ERR = e

try:
    from filter_patches import (  # D 同学
        filter_patches, sample_visualization, compute_tissue_ratio)
except Exception as e:
    filter_patches = None
    sample_visualization = None
    compute_tissue_ratio = None
    _FILTER_ERR = e

try:
    from h5_storage import build_h5          # 任务②：H5 存储（CLAM 兼容 /coords）
except Exception as e:
    build_h5 = None
    _H5_ERR = e

try:
    from PIL import Image
except Exception:
    Image = None


# ============================================================
# 统一异常层次
# ============================================================
class PipelineError(RuntimeError):
    """流水线统一异常基类，保留原始异常上下文。"""


class ConfigError(PipelineError):
    """配置/参数错误（可恢复，用户应修改参数）。"""


class StageError(PipelineError):
    """某个阶段执行失败（B/C/D 模块异常）。"""


# ============================================================
# 配置数据类（所有参数集中管理，便于写 manifest）
# ============================================================
@dataclass
class PipelineConfig:
    # —— 输入输出 ——
    slides_dir: str
    out_dir: str = 'patches_pipeline'
    # —— 输出模式（三种分块方式）——
    # inline:      边分块边过滤，patch 直接存入 kept/discarded（单份数据，默认）
    # save_all:    仅分块，全部 patch 存单一目录，附白/黑名单 CSV（不复制）
    # coords_only: 不输出图像，仅生成含 x/y 坐标位置信息的白/黑名单 CSV
    output_mode: str = 'inline'
    # —— 切块参数（C 任务）——
    patch_size: int = 256
    level: int = 1                  # level1 ≈ 20x（基于 MPP/2）
    max_patches_per_slide: Optional[int] = None
    tissue_prefilter: bool = True   # C 的 is_foreground 预过滤
    tissue_locate: bool = False     # True=缩略图定位组织中心再切块（省时）
    tissue_locate_level: int = 7    # 缩略图层级（越小越快但越粗）
    tissue_box_half: int = 8192     # 组织中心半边长（level0 像素）
    # —— 质量筛选参数（D 任务）——
    method: str = 'combined'        # gray / otsu / color / combined
    min_tissue_ratio: float = 0.5
    white_threshold: int = 230     # 仅 method=gray 用
    s_min: float = 0.05
    s_max: float = 0.99
    v_min: float = 0.10
    v_max: float = 0.88
    # —— 可视化 ——
    sample_num: int = 18
    # —— H5 存储（对应待办②）——
    save_h5: bool = False           # True=额外输出 <slide>.h5（CLAM 兼容 /coords）
    h5_store_images: bool = False   # True=连像素一起存进 h5（体积与 PNG 量级相当）
    h5_compression: str = 'gzip'    # gzip / lzf / none（仅存像素时生效）
    h5_center: str = ''             # 多中心标识（预留，默认空）
    # —— 执行 ——
    workers: int = 1
    log_file: str = 'preproc.log'
    seed: int = 42

    def validate(self) -> None:
        """参数合法性校验，失败抛 ConfigError。"""
        if self.patch_size <= 0:
            raise ConfigError(f'patch_size 必须 > 0，当前 {self.patch_size}')
        if self.level < 0:
            raise ConfigError(f'level 必须 >= 0，当前 {self.level}')
        if not 0.0 <= self.min_tissue_ratio <= 1.0:
            raise ConfigError(f'min_tissue_ratio 应在 [0,1]，当前 {self.min_tissue_ratio}')
        if self.method not in ('gray', 'otsu', 'color', 'combined'):
            raise ConfigError(f'未知 method: {self.method}')
        if self.output_mode not in ('inline', 'save_all', 'coords_only'):
            raise ConfigError(
                f'未知 output_mode: {self.output_mode}（可选 inline/save_all/coords_only）')
        if self.h5_store_images and self.output_mode == 'coords_only':
            raise ConfigError(
                'coords_only 模式不产生图像，无法 --h5-store-images；'
                '请改用 inline/save_all，或去掉该开关（只存坐标）')
        if self.save_h5 and self.h5_compression not in ('gzip', 'lzf', 'none'):
            raise ConfigError(
                f'未知 h5_compression: {self.h5_compression}（可选 gzip/lzf/none）')


# ============================================================
# 复现信息（写进 manifest，保证结果可追溯）
# ============================================================
def _code_version() -> Optional[str]:
    """返回当前代码的 git 短 commit；不在 git 仓库中时返回 None。"""
    try:
        import subprocess
        out = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                      cwd=str(HERE), text=True,
                                      stderr=subprocess.DEVNULL)
        return out.strip() or None
    except Exception:
        return None


def _probe_env() -> Dict[str, Any]:
    """记录关键依赖版本：同一份代码在不同版本库上可能给出不同结果。"""
    env: Dict[str, Any] = {}
    try:
        env['python'] = sys.version.split()[0]
    except Exception:
        env['python'] = None
    try:
        env['numpy'] = np.__version__
    except Exception:
        env['numpy'] = None
    for mod in ('PIL', 'openslide'):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    return env


# ============================================================
# 流水线主体
# ============================================================
class PreprocessingPipeline:
    """端到端预处理流水线。

    用法：
        cfg = PipelineConfig(slides_dir='formatted_data/camelyon16/test/images')
        pipe = PreprocessingPipeline(cfg)
        manifest = pipe.run()
    """

    SLIDE_SUFFIXES = ('.svs', '.tif', '.tiff')

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.config.validate()
        self.logger = self._configure_logging()
        self._check_dependencies()

    # ---------- 公共入口 ----------
    def run(self) -> Dict[str, Any]:
        """执行 A→B→C→D 全链路，返回 manifest 字典。"""
        slides = self._stage_scan_slides()              # A：数据集扫描
        if not slides:
            self.logger.warning('未发现切片文件，流水线提前结束')
            return {'config': asdict(self.config), 'slides': []}

        manifest = {
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'code_version': _code_version(),
            'argv': sys.argv,
            'env': _probe_env(),
            'config': asdict(self.config),
            'slides': [],
        }

        for slide_path in slides:
            slide_id = Path(slide_path).stem
            self.logger.info(f'==== 处理切片 {slide_id} ====')
            entry = self._process_one_slide(slide_path, slide_id)
            manifest['slides'].append(entry)

        manifest_path = Path(self.config.out_dir) / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding='utf-8')
        self.logger.info(f'manifest 已生成：{manifest_path}')
        return manifest

    # ---------- 单切片处理 ----------
    def _process_one_slide(self, slide_path: str, slide_id: str) -> Dict[str, Any]:
        """对单张切片走 B→C→D 三步，返回该切片的 manifest 条目。"""
        entry: Dict[str, Any] = {
            'slide_id': slide_id,
            'slide_path': slide_path,
            'patch_dir': None,
            'n_patches': 0,
            'n_kept': 0,
            'n_discarded': 0,
            'whitelist': None,
            'blacklist': None,
            'h5': None,
            'sample_visual': None,
            'status': 'ok',
            'error': None,
        }
        try:
            patch_dir, n_patches, wl_rows, bl_rows = \
                self._stage_patch_and_filter(slide_path, slide_id)   # B+C+D 单遍
            entry['patch_dir'] = str(patch_dir)
            entry['n_patches'] = n_patches
            entry['n_kept'] = len(wl_rows)
            entry['n_discarded'] = len(bl_rows)

            with_coords = self.config.output_mode == 'coords_only'
            self._write_csv(patch_dir / 'whitelist.csv', wl_rows, with_coords)
            self._write_csv(patch_dir / 'blacklist.csv', bl_rows, with_coords)
            entry['whitelist'] = f'{slide_id}/whitelist.csv'
            entry['blacklist'] = f'{slide_id}/blacklist.csv'

            sample_path = self._stage_visual(patch_dir, wl_rows, bl_rows)  # D 可视化
            if sample_path:
                entry['sample_visual'] = f'{slide_id}/{sample_path.name}'

            if self.config.save_h5:
                h5_path = self._stage_h5(slide_path, patch_dir, slide_id, wl_rows, bl_rows)
                entry['h5'] = f'{slide_id}/{h5_path.name}'

        except PipelineError as e:
            entry['status'] = 'failed'
            entry['error'] = f'{type(e).__name__}: {e}'
            self.logger.exception(f'切片 {slide_id} 处理失败')
        except Exception as e:
            entry['status'] = 'failed'
            entry['error'] = f'{type(e).__name__}: {e}'
            self.logger.exception(f'切片 {slide_id} 出现未预期异常')
        return entry

    # ---------- A：扫描切片目录 ----------
    def _stage_scan_slides(self) -> List[str]:
        """A 同学职责：按规范目录结构扫描所有切片文件。"""
        root = Path(self.config.slides_dir)
        if not root.exists():
            raise ConfigError(f'slides_dir 不存在：{root}')
        slides = [str(p) for p in sorted(root.rglob('*'))
                  if p.suffix.lower() in self.SLIDE_SUFFIXES]
        self.logger.info(f'[A] 扫描到 {len(slides)} 张切片：{root}')
        return slides

    # ---------- B+C+D：读取 + 切块 + 筛选（单遍完成） ----------
    def _stage_patch_and_filter(self, slide_path: str, slide_id: str):
        """B 读取 + C 切块 + D 筛选一遍完成，按 output_mode 决定磁盘产物。

        inline:      每切一块立即算组织占比，直接存入 kept/ 或 discarded/（单份数据）
        save_all:    patch 全部存 slide_dir 平铺目录（不复制、不分目录）
        coords_only: 不落盘任何图像，仅记录坐标信息
        返回 (slide_dir, n_patches, wl_rows, bl_rows)，
        行格式 (filename, ratio)；coords_only 时为 (filename, ratio, x, y, level)。
        """
        if SlideReader is None:
            raise StageError(f'SlideReader 导入失败：{_SLIDE_READER_ERR}')
        if create_patches is None:
            raise StageError(f'patching.create_patches 导入失败：{_PATCHING_ERR}')
        if compute_tissue_ratio is None:
            raise StageError(f'filter_patches.compute_tissue_ratio 导入失败：{_FILTER_ERR}')

        cfg = self.config
        mode = cfg.output_mode
        slide_dir = Path(cfg.out_dir) / slide_id
        slide_dir.mkdir(parents=True, exist_ok=True)

        if mode == 'inline':
            kept_dir = slide_dir / 'kept'
            discarded_dir = slide_dir / 'discarded'
            kept_dir.mkdir(exist_ok=True)
            discarded_dir.mkdir(exist_ok=True)
        else:
            kept_dir = discarded_dir = None

        wl_rows: List[Tuple] = []
        bl_rows: List[Tuple] = []

        # 可选：缩略图定位组织中心，避免在空白背景上浪费切块
        region = None
        if cfg.tissue_locate:
            try:
                region = self._locate_tissue(slide_path, slide_id)
            except Exception as e:
                self.logger.warning(f'[B] {slide_id} 组织定位失败，回退整张扫盲切块: {e}')
                region = None

        def on_patch(patch_filename: str, x: int, y: int, patch) -> Any:
            """逐块回调：算组织占比 → 记白/黑名单 → 按模式决定落盘位置。"""
            err = None
            try:
                ratio = compute_tissue_ratio(
                    patch, method=cfg.method,
                    white_threshold=cfg.white_threshold,
                    s_min=cfg.s_min, s_max=cfg.s_max,
                    v_min=cfg.v_min, v_max=cfg.v_max)
            except Exception as e:
                ratio, err = 0.0, f'compute-failed:{type(e).__name__}'

            kept = (not err) and ratio >= cfg.min_tissue_ratio
            rows = wl_rows if kept else bl_rows
            if mode == 'coords_only':
                # 不输出图像：CSV 额外记录 x/y/level 位置信息，方便事后定位切块
                rows.append((patch_filename,
                             err if err else f'{ratio:.4f}', x, y, cfg.level))
                return False
            rows.append((patch_filename, err if err else f'{ratio:.4f}'))
            if mode == 'inline':
                # 只返回目标路径，由 create_patches 统一落盘一次（避免双重写盘）
                return str((kept_dir if kept else discarded_dir) / patch_filename)
            return None  # save_all：按默认路径存入 slide_dir

        try:
            n = create_patches(
                slide_path,
                str(slide_dir),
                patch_size=cfg.patch_size,
                level=cfg.level,
                max_patches=cfg.max_patches_per_slide,
                region=region,
                on_patch=on_patch,
            )
        except Exception as e:
            raise StageError(f'切块失败 {slide_id}: {e}') from e

        self.logger.info(
            f'[B+C+D] {slide_id} mode={mode} 完成：{n} 个前景 patch，'
            f'保留 {len(wl_rows)}，丢弃 {len(bl_rows)}'
            + (f' (组织定位区域 {region})' if region else '')
        )
        return slide_dir, n, wl_rows, bl_rows

    def _locate_tissue(self, slide_path: str, slide_id: str) -> Optional[Tuple[int, int, int, int]]:
        """在低分辨率缩略图上找组织富集区域，返回 (x0, y0, w0, h0) level0 坐标。"""
        reader = SlideReader(slide_path)
        try:
            info = reader.get_info()
            dims = info['dimensions']
            downs = info['downsamples']
            tl = self.config.tissue_locate_level
            if tl >= len(dims):
                tl = len(dims) - 1
            tw, th = dims[tl]
            thumb = reader.read_region(0, 0, level=tl, width=tw, height=th).convert('L')
            arr = np.asarray(thumb)
            tissue = arr < 200  # 非白即组织（粗判）
            ys, xs = np.where(tissue)
            tissue_ratio = float(tissue.mean())
            if len(xs) == 0:
                self.logger.info(f'[B] {slide_id} 缩略图未检出组织，回退整张')
                return None
            cx = int((xs.min() + xs.max()) / 2 * downs[tl])
            cy = int((ys.min() + ys.max()) / 2 * downs[tl])
            half = self.config.tissue_box_half
            x0 = max(0, cx - half)
            y0 = max(0, cy - half)
            self.logger.info(
                f'[B] {slide_id} 缩略图组织占比 {tissue_ratio:.2%}，'
                f'定位中心=({cx},{cy})，切块区域=({x0},{y0},{2*half},{2*half})'
            )
            return (x0, y0, 2 * half, 2 * half)
        finally:
            reader.close()

    # ---------- 名单 CSV 输出 ----------
    @staticmethod
    def _write_csv(path: Path, rows: List[Tuple], with_coords: bool) -> None:
        """写白/黑名单 CSV；coords_only 模式额外带 x/y/level 位置信息列。"""
        header = (['filename', 'tissue_ratio', 'x', 'y', 'level'] if with_coords
                  else ['filename', 'tissue_ratio'])
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    # ---------- D：样例可视化 ----------
    def _stage_visual(self, patch_dir: Path,
                      wl_rows: List[Tuple], bl_rows: List[Tuple]) -> Optional[Path]:
        """生成混合抽样拼图（coords_only 无图像，跳过）。"""
        if sample_visualization is None:
            return None
        mode = self.config.output_mode
        if mode == 'coords_only':
            return None
        out = patch_dir / 'sample_preproc.png'
        try:
            if mode == 'inline':
                r = sample_visualization(str(patch_dir / 'kept'),
                                         str(patch_dir / 'discarded'),
                                         str(out), n=self.config.sample_num,
                                         seed=self.config.seed)
            else:  # save_all：从平铺目录按名单取样
                r = sample_visualization(None, None, str(out),
                                         n=self.config.sample_num,
                                         seed=self.config.seed,
                                         kept_files=[str(patch_dir / row[0]) for row in wl_rows],
                                         discarded_files=[str(patch_dir / row[0]) for row in bl_rows])
            self.logger.info(f'[D] 样例可视化：{out}')
            return Path(r) if r else None
        except Exception as e:
            self.logger.warning(f'[D] 可视化失败：{e}')
            return None

    # ---------- 任务②：H5 存储 ----------
    def _stage_h5(self, slide_path: Path, patch_dir: Path, slide_id: str,
                  wl_rows: List[Tuple], bl_rows: List[Tuple]) -> Path:
        """白/黑名单 + 坐标写入 <slide>.h5（可选连像素一起存）。

        判定仍然来自白/黑名单，h5 只是载体；两种模式写出的 /coords、/kept 完全同源，
        下游拿 h5 训练时不需要关心当初是哪一种落盘方式。
        """
        if build_h5 is None:
            raise StageError(f'h5_storage 导入失败：{_H5_ERR}（请先 pip install h5py）')
        cfg = self.config

        resolver = None
        if cfg.h5_store_images:
            if Image is None:
                raise StageError('Pillow 未安装，无法 --h5-store-images')
            if cfg.output_mode == 'coords_only':
                raise StageError('coords_only 没有图像，不能存像素')

            def resolver(fn: str, kept: bool):
                for cand in (patch_dir / ('kept' if kept else 'discarded') / fn,
                             patch_dir / fn):
                    if cand.exists():
                        return Image.open(cand)
                raise FileNotFoundError(f'找不到 patch 图像：{fn}')

        out = build_h5(
            patch_dir / f'{slide_id}.h5',
            slide_id=slide_id,
            wsi_path=str(slide_path),
            wl_rows=wl_rows,
            bl_rows=bl_rows,
            patch_size=cfg.patch_size,
            level=cfg.level,
            method=cfg.method,
            min_tissue_ratio=cfg.min_tissue_ratio,
            store_images=cfg.h5_store_images,
            image_resolver=resolver,
            compression=(None if cfg.h5_compression == 'none' else cfg.h5_compression),
            center=cfg.h5_center or None,
        )
        size_mb = out.stat().st_size / 1024 / 1024
        self.logger.info(
            f'[H5] {slide_id}: {len(wl_rows)} 白 + {len(bl_rows)} 黑 → {out.name} '
            f'({size_mb:.2f} MB, 存像素={cfg.h5_store_images})'
        )
        return out

    # ---------- 基础设施 ----------
    def _check_dependencies(self) -> None:
        """导入失败时给出明确错误（不要静默）。"""
        if SlideReader is None:
            raise StageError(
                f'B 同学的 SlideReader 导入失败：{_SLIDE_READER_ERR}\n'
                '请先 pip install openslide-python openslide-bin'
            )
        if create_patches is None:
            raise StageError(f'C 同学的 patching 模块导入失败：{_PATCHING_ERR}')
        if filter_patches is None:
            raise StageError(f'D 同学的 filter_patches 模块导入失败：{_FILTER_ERR}')

    def _configure_logging(self) -> logging.Logger:
        """统一日志：文件 + 控制台双输出，时间戳 + 级别。"""
        logger = logging.getLogger('preproc')
        logger.setLevel(logging.INFO)
        logger.handlers.clear()

        fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                                 datefmt='%Y-%m-%d %H:%M:%S')

        # 文件 handler
        Path(self.config.out_dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(self.config.out_dir) / self.config.log_file
        fh = logging.FileHandler(log_path, mode='w', encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        # 控制台 handler
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        return logger


# ============================================================
# CLI 入口（run_preprocessing.py 会调用这个）
# ============================================================
def build_config_from_args(argv: List[str]) -> PipelineConfig:
    """从命令行参数构造 PipelineConfig。"""
    import argparse
    p = argparse.ArgumentParser(
        description='病理图像端到端预处理流水线（E 同学集成）'
    )
    p.add_argument('--slides-dir', required=True, help='切片根目录（递归扫描 svs/tif）')
    p.add_argument('--out-dir', default='patches_pipeline')
    p.add_argument('--output-mode', default='inline',
                   choices=['inline', 'save_all', 'coords_only'],
                   help='输出模式：inline=边分块边过滤直接存 kept/discarded（单份，默认）；'
                        'save_all=全部 patch 存单一目录+名单 CSV；'
                        'coords_only=不存图像，仅输出含 x/y 坐标的名单 CSV')
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--level', type=int, default=1)
    p.add_argument('--max-patches-per-slide', type=int, default=None)
    p.add_argument('--tissue-locate', action='store_true',
                   help='开启缩略图组织定位（省时，推荐演示用）')
    p.add_argument('--tissue-locate-level', type=int, default=7)
    p.add_argument('--tissue-box-half', type=int, default=8192)
    p.add_argument('--method', default='combined',
                   choices=['gray', 'otsu', 'color', 'combined'])
    p.add_argument('--min-tissue-ratio', type=float, default=0.5)
    p.add_argument('--white-thresh', type=int, default=230)
    p.add_argument('--s-min', type=float, default=0.05)
    p.add_argument('--s-max', type=float, default=0.99)
    p.add_argument('--v-min', type=float, default=0.10)
    p.add_argument('--v-max', type=float, default=0.88)
    p.add_argument('--sample-num', type=int, default=18)
    p.add_argument('--save-h5', action='store_true',
                   help='额外输出 <slide>.h5（/coords + /kept + /ratio，CLAM 兼容）')
    p.add_argument('--h5-store-images', action='store_true',
                   help='把像素也写进 h5 的 /images（体积与 PNG 量级相当；'
                        'coords_only 模式不可用）')
    p.add_argument('--h5-compression', default='gzip',
                   choices=['gzip', 'lzf', 'none'],
                   help='h5 内图像压缩方式（仅 --h5-store-images 时生效）')
    p.add_argument('--h5-center', default='',
                   help='多中心标识（预留，写进 h5 attrs）')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--log-file', default='preproc.log')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)

    return PipelineConfig(
        slides_dir=args.slides_dir,
        out_dir=args.out_dir,
        output_mode=args.output_mode,
        patch_size=args.patch_size,
        level=args.level,
        max_patches_per_slide=args.max_patches_per_slide,
        tissue_locate=args.tissue_locate,
        tissue_locate_level=args.tissue_locate_level,
        tissue_box_half=args.tissue_box_half,
        method=args.method,
        min_tissue_ratio=args.min_tissue_ratio,
        white_threshold=args.white_thresh,
        s_min=args.s_min, s_max=args.s_max,
        v_min=args.v_min, v_max=args.v_max,
        sample_num=args.sample_num,
        save_h5=args.save_h5,
        h5_store_images=args.h5_store_images,
        h5_compression=args.h5_compression,
        h5_center=args.h5_center,
        workers=args.workers,
        log_file=args.log_file,
        seed=args.seed,
    )


def main(argv: Optional[List[str]] = None) -> int:
    """CLI 主入口，返回退出码（0 成功 / 1 失败）。"""
    cfg = build_config_from_args(sys.argv[1:] if argv is None else argv)
    try:
        pipe = PreprocessingPipeline(cfg)
        manifest = pipe.run()
    except ConfigError as e:
        print(f'[配置错误] {e}', file=sys.stderr)
        return 2
    except PipelineError as e:
        print(f'[流水线错误] {e}', file=sys.stderr)
        return 1
    print(f'预处理完成：处理 {len(manifest["slides"])} 张切片')
    return 0


if __name__ == '__main__':
    sys.exit(main())
