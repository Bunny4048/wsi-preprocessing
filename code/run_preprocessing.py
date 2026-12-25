# -*- coding: utf-8 -*-
"""
run_preprocessing.py — CLI 入口（薄壳）

实际逻辑在 pipeline.py 的 PreprocessingPipeline 类中。
用法示例见同目录 README.md。

用法：
    python run_preprocessing.py --slides-dir ./data/wsi --out-dir ./data/patches \\
        --level 1 --method combined --max-patches-per-slide 100

三种输出模式 --output-mode：
    inline      边分块边过滤，直接存 kept/discarded（默认，单份数据）
    save_all    仅分块，全量 patch 存单一目录 + 白/黑名单 CSV
    coords_only 不存图像，仅输出含 x/y/level 坐标的白/黑名单 CSV

完整参数说明见 pipeline.PipelineConfig 或《预处理技术报告》。
"""
import sys

from pipeline import main

if __name__ == '__main__':
    sys.exit(main())
