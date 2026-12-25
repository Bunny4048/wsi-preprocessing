# 病理图像数据预处理 — 代码运行说明

> **阅读顺序**：先阅读 `../preprocessing_report.md`（预处理完整报告，了解技术流程），再按本文件运行代码。

---

## 一、目录结构与数据放置

```
code/
├── data/
│   ├── wsi/                   # ← 把下载的 Camelyon .tif 切片放在这里（空目录需自行放入数据）
│   └── patches/               # 运行输出目录（预建占位，运行时也会自动创建）
├── reorganize_dataset.py      # 数据集目录处理脚本
├── slide_reader.py            # WSI 读取代码（支持 TIF/SVS）
├── patching.py                # 切块代码（支持逐块回调）
├── patching_config.yaml       # 参数说明（参考基线，非运行必需，默认值见 pipeline.py）
├── filter_patches.py          # 背景去除代码（灰度/Otsu/HSV/combined）
├── pipeline.py                # 端到端流水线（三种输出模式 + h5 开关）
├── run_preprocessing.py       # CLI 入口
├── h5_storage.py              # HDF5 坐标存储（CLAM 兼容 /coords）与读取数据集
├── verify_h5.py               # h5 产物校验（结构 / 名单对齐 / 像素抽查）
├── compare_modes.py           # 两种输出模式一致性回归对比
├── rebuild_detail.py           # 从已有输出重建逐条明细 CSV
├── generate_report.py          # 报告生成辅助
├── requirements.txt           # Python 依赖列表
└── README.md                  # 本文件
```

- **WSI 原图体积大，不随包分发**：请自行下载数据集，把 `.tif` 切片放入 `data/wsi/`（也支持 `.tiff`/`.svs`）
- 所有命令都在 `code/` 目录下执行

---

## 二、环境配置

- Python ≥ 3.9，Windows / Linux / macOS

```bash
# 已在本 code/ 目录下
pip install -r requirements.txt
```

依赖清单（见 `requirements.txt`）：

```
numpy>=1.24
Pillow>=10.0
h5py>=3.8
openslide-python>=1.3.1
openslide-bin>=4.0.0.6   # Windows 专用
jinja2>=3.1
```

> Windows 上若报 `OpenSlide library not found`，请确认已安装 `openslide-bin`，详见报告 6.1 节。

---

## 三、三种分块输出模式（--output-mode）

原有流程会先输出全部 patch，再复制进 kept/discarded，产生两份数据。现支持三种模式，按需选择：

| 模式 | 说明 | 磁盘产物（每个切片一个子目录） |
|------|------|------|
| `inline`（**默认**） | **边分块边过滤**：每切一块立即计算组织占比，直接存入 `kept/` 或 `discarded/`，只产生一份图像 | `kept/`、`discarded/`、`whitelist.csv`、`blacklist.csv`、`sample_preproc.png` |
| `save_all` | **仅分块**：全部 patch 存同一平铺目录，不复制、不分目录 | 全部 patch PNG（单份）+ `whitelist.csv` + `blacklist.csv` + `sample_preproc.png` |
| `coords_only` | **不输出图像块**：仅生成名单 CSV，表格包含 patch 位置信息（`filename, tissue_ratio, x, y, level` 列，x/y 为 level0 坐标），方便事后按坐标定位切块 | `whitelist.csv`、`blacklist.csv` |

三种模式都会在输出根目录生成 `manifest.json`（全局清单 + 参数记录）。`coords_only` 思路可对照 CLAM `create_patches` 用 h5 存坐标的做法——本项目用 CSV 记录同样的定位信息，更轻量易读。

---

## 三点五、H5 坐标存储（可选，`--save-h5`）

流水线可在输出名单的同时，把 patch 坐标写成一个 `.h5`（CLAM 兼容的 `/coords`）。只存坐标时，一张全量切片约 50 KB。

| 数据集 / 属性 | 类型 / 含义 |
|---|---|
| `/coords` | int32 `(N, 2)`，patch 左上角 level0 像素坐标 |
| `/kept` | uint8 `(N,)`，1 = 白名单，0 = 黑名单 |
| `/ratio` | float32 `(N,)`，组织占比（与 CSV 同源） |
| `/images` | uint8 `(N,h,w,3)`，仅 `--h5-store-images` 时写入 |
| attrs | `slide_id`、`wsi_path`、`patch_size`、`level`、`n_patches`、`n_kept`、`n_discarded`、`method`、`min_tissue_ratio`、`store_images`、`center` |

| 参数 | 作用 |
|---|---|
| `--save-h5` | 额外输出 `<slide_id>.h5`（默认只存坐标） |
| `--h5-store-images` | 连像素一起存进 h5（体积回到 PNG 量级；`coords_only` 下不可用） |
| `--h5-compression` | `gzip` / `lzf` / `none`（仅存像素时生效） |

校验 h5 产物（结构、名单对齐、像素抽查）：

```bash
python verify_h5.py --patch-dir ./data/patches/test_128 \
  --h5 ./data/patches/test_128/test_128.h5 \
  --wsi ./data/wsi/test_128.tif --samples 100
```

下游读取直接用 `h5_storage.H5PatchDataset`；h5 里没有 `/images` 时，按坐标回原切片 `read_region` 取图。

---

## 四、运行示例

```bash
# 模式 1（默认）：边分块边过滤，直接存 kept/discarded
python run_preprocessing.py \
  --slides-dir ./data/wsi \
  --out-dir ./data/patches \
  --level 1 --patch-size 256 \
  --method combined --min-tissue-ratio 0.5

# 模式 2：仅分块（单份全量 patch）+ 白/黑名单
python run_preprocessing.py \
  --slides-dir ./data/wsi \
  --out-dir ./data/patches \
  --output-mode save_all

# 模式 3：不落图，仅名单 CSV（含 x/y/level 坐标）
python run_preprocessing.py \
  --slides-dir ./data/wsi \
  --out-dir ./data/patches \
  --output-mode coords_only

# 模式 3 附：同时产出 h5（只存坐标，约 50 KB/张）
python run_preprocessing.py \
  --slides-dir ./data/wsi \
  --out-dir ./data/patches \
  --output-mode coords_only --save-h5
```

常用可选参数：

- `--tissue-locate`：缩略图定位组织区域再切块，避免在空白背景上浪费切块（推荐开启）
- `--max-patches-per-slide 100`：调试时限制单张切片最大切块数
- `--method gray|otsu|color|combined`：组织占比算法（默认 combined）

---

## 五、结果查看

- `data/patches/<切片名>/`：该切片的输出（按模式见上表）
- `data/patches/manifest.json`：每张切片的处理状态、patch 数量、白/黑名单路径
- `whitelist.csv` / `blacklist.csv`：组织占比 ≥ / < 阈值（默认 0.5）的 patch 索引

完整技术细节（金字塔层级、坐标映射、过滤算法、踩坑记录）见 `../preprocessing_report.md`。
