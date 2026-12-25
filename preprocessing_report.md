# 病理图像数据预处理报告

# 1 引言/预处理概述

## 1.1 项目整体背景

本项目为**病理图像染色标准化**课题，旨在消除不同病理切片之间的染色差异，提升深度学习模型在跨数据集场景下的泛化能力。

预处理模块是整个课题的第一步，其输出数据的质量直接影响后续染色标准化算法的效果。

## 1.2 预处理模块目标

本模块的核心目标：

- **读取大尺寸 WSI 金字塔 `.tif` 病理全切片**：支持 TIF/SVS 两种主流格式，正确解析多层金字塔结构
- **去除空白背景，筛选有效组织区域**：基于前景分割算法识别并剔除无组织的空白玻璃区域
- **将超大 WSI 切分为固定大小 Patch 小图**：采用滑动窗口切块策略，生成 256×256 的 patch 并保存为 PNG
- **产出可供后续 NMF/GAN 染色标准化算法直接使用的数据**：输出 patch 图像 + 索引 CSV + manifest 清单

## 1.4 报告文档说明

本报告完整描述预处理模块的数据集准备、WSI 读取、前景分割、切块去背景的全流程，包含参数设置、代码实现、实验结果，为团队成员和后续模块开发者提供可复现的参考文档。

---

# 2 数据集准备

## 2.1 数据集介绍

### 2.1.1 使用的数据集

本项目使用 **Camelyon16**（可选扩展至 Camelyon17）公开数据集：

- **任务类型**：乳腺癌淋巴结转移 WSI 肿瘤检测
- **数据来源**：Grand-Challenge Camelyon 竞赛（https://camelyon17.grand-challenge.org/Data/）
- **样本类型**：
  - `normal`：正常淋巴结样本
  - `tumor`：含肿瘤转移的淋巴结样本

### 2.1.2 文件格式

- **主格式**：**金字塔 TIFF（`.tif`）**，每张切片为多分辨率的金字塔结构
- **兼容格式**：`.svs`（Aperio ScanScope 专有格式），读取接口统一兼容两种格式

### 2.1.3 图像特点

- **超大尺寸**：原生分辨率下可达 96256 × 218624 像素（超过 2 万像素边长）
- **多层金字塔**：单张切片包含 4~10 个分辨率层级
- **普通图像库无法直接读取**：PIL/OpenCV 等常规库无法处理这种金字塔结构

### 2.1.4 样本说明

本实验选取 **少量测试样本（1-2 张）** 进行调试：

- 选用 `normal_004.tif`（正常样本）作为验证切片
- 完整 Camelyon16 数据集约 170 张切片，体积超过 200GB，适合在调试完成后批量运行
- 本报告侧重于方法验证与流程打通，全量数据待后续扩展

## 2.2 数据来源与目录结构

### 2.2.1 数据来源

- **官方地址**：https://camelyon17.grand-challenge.org/Data/

### 2.2.2 本地目录结构

```
./data
├── wsi/                    # 存放原始 WSI tif 大图
│   └── normal_004.tif
└── patches/                # 输出 patch png 和索引 csv
    ├── kept/               # 保留的有效组织 patch
    └── discarded/          # 被过滤的背景 patch
```

根目录（即当前文件夹 `data-processing/`）完整结构：

```
data-processing/                # 交付包根目录（本文件夹）
├── code/                        # Python 源码（运行说明 README 在此目录）
│   ├── reorganize_dataset.py   # 数据集整理脚本
│   ├── slide_reader.py         # WSI 读取（TIF/SVS）
│   ├── patching.py             # 切块（支持逐块回调）
│   ├── patching_config.yaml    # 参数说明（参考基线，非运行必需）
│   ├── filter_patches.py       # 质量筛选
│   ├── pipeline.py             # 端到端流水线（三种输出模式）
│   ├── run_preprocessing.py    # CLI 入口
│   ├── generate_report.py      # 报告生成辅助
│   ├── requirements.txt        # 依赖清单
│   └── README.md               # 运行说明（先读报告，再按此运行代码）
├── data/                        # 运行时数据目录（空目录已随包预建占位）
│   ├── wsi/                     # ← 运行前把下载的 .tif 切片放这里
│   └── patches/                 # 流水线输出目录（运行时自动创建）
└── preprocessing_report.md      # 预处理报告（本文档）
```

> **说明**：原始 WSI 大图体积过大，不随包分发。`code/data/wsi/` 已预建为空目录，运行前把下载的 `.tif` 切片放入其中，输出写入 `code/data/patches/`（见 4.4.2 节运行命令）。运行产物样例（CSV 片段、patch 文件名）见第 5 章与附录 C。

## 2.3 数据集版本与约束

### 2.3.1 样本分辨率

以 `normal_004.tif` 为例：

| 属性 | 值 |
|------|----|
| 切片格式 | Philips TIF |
| 原生尺寸 (Level 0) | 96256 × 218624 像素 |
| 物理分辨率 | 0.243 μm/像素 |
| 金字塔层级数 | 10 层 |

### 2.3.2 金字塔层级说明

OpenSlide 金字塔存储从高到低逐级降采样：

```
Level 0: 96256 × 218624      （原生分辨率，1×）
Level 1: ~24064 × ~54656     （降采样 ~4×，约 20× 放大率）
Level 2: ~6016 × ~13664      （降采样 ~16×）
Level 3: ~3008 × ~6832       （降采样 ~32×）
...
Level 9: 缩略图级别
```

### 2.3.3 输出产物说明

本预处理模块的输出产物将直接供后续步骤2（NMF/GAN 染色标准化）使用，包括：
- 经过质量筛选的 patch PNG 图像集合
- patch 索引 CSV 文件（记录坐标与元信息）
- manifest.json 清单文件（供下游模块读取）

---

# 3 WSI 全切片图像读取实现

## 3.1 工具库选型

### 3.1.1 主选方案：OpenSlide

**选择 OpenSlide 的原因**：

- 专门为病理金字塔 WSI 设计的读取库
- 支持 `.tif`、`.svs`、`.ndpi` 等多种主流 WSI 格式
- C 库 + Python 绑定，读取效率高
- 提供统一的 `read_region(x, y, level, size)` 接口
- 正确处理金字塔坐标映射

### 3.1.2 备选方案

| 库 | 优点 | 局限 |
|----|------|------|
| `tifffile` | 纯 Python，安装简单 | 无法解析金字塔结构，不支持 SVS |
| `ASAP` | 专用于 Philips 切片 | 仅限特定厂商格式 |
| `pyvips` | 高性能图像处理 | WSI 支持不如 OpenSlide 完善 |

### 3.1.3 环境依赖

```
# Python 依赖
numpy>=1.24
Pillow>=10.0
openslide-python>=1.3.1
openslide-bin>=4.0.0.6   # Windows 专用，自动提供 DLL
```

**系统差异**：
- **Windows**：`openslide-bin` 包自动包含 OpenSlide DLL，无需额外配置
- **Linux**：需通过包管理器安装 `libopenslide-dev`
- **macOS**：需通过 Homebrew 安装 `openslide`

## 3.2 文件读取逻辑

### 3.2.1 核心读取流程

```python
import openslide

# 加载 WSI 文件
slide = openslide.OpenSlide('normal_004.tif')

# 读取金字塔元信息
level_count = slide.level_count          # 金字塔层级数
level_dimensions = slide.level_dimensions # 每层的 (width, height)
level_downsamples = slide.level_downsamples # 每层的降采样比

# 读取指定区域
img = slide.read_region(
    (x, y),      # Level 0 坐标系下的左上角坐标
    level,        # 金字塔层级
    (width, height)  # 输出尺寸
)
img = img.convert('RGB')  # 转换为 RGB 格式
```

### 3.2.2 TIF/SVS 兼容设计

封装 `SlideReader` 类统一两种格式的读取接口：

```python
class SlideReader:
    """SVS/TIF 病理切片读取封装类"""
    
    def __init__(self, slide_path):
        """
        自动识别文件格式并加载。
        TIF 和 SVS 均通过 OpenSlide 统一处理，
        上层代码无需关心格式差异。
        """
        if not os.path.exists(slide_path):
            raise FileNotFoundError(f"文件不存在: {slide_path}")
        self.slide = openslide.OpenSlide(slide_path)
        self.level_count = self.slide.level_count
        self.level_dimensions = self.slide.level_dimensions
        self.level_downsamples = self.slide.level_downsamples
    
    def get_info(self):
        """获取切片元信息"""
        return {
            'levels': self.level_count,
            'dimensions': self.level_dimensions,
            'downsamples': self.level_downsamples
        }
    
    def read_region(self, x, y, level=0, width=512, height=512):
        """读取指定区域，返回 RGB PIL 图像"""
        if width <= 0 or height <= 0:
            raise ValueError("读取区域大小必须大于 0")
        if level < 0 or level >= self.level_count:
            raise ValueError(f"level {level} 不存在")
        img = self.slide.read_region(
            (int(x), int(y)), level, (int(width), int(height))
        )
        return img.convert('RGB')
    
    def close(self):
        self.slide.close()
```

## 3.3 读取测试实验

### 3.3.1 TIF 文件测试

**测试代码**：

```python
from slide_reader import SlideReader

reader = SlideReader('normal_004.tif')
info = reader.get_info()
print(f"层级数: {info['levels']}")
for i, (w, h) in enumerate(info['dimensions']):
    ds = info['downsamples'][i]
    print(f"  Level {i}: {w} × {h}, downsample={ds:.4f}")

# 测试读取
img = reader.read_region(0, 0, level=1, width=512, height=512)
print(f"读取成功: {img.size}, 模式: {img.mode}")
reader.close()
```

**运行输出**：

```
层级数: 10
  Level 0: 96256 × 218624, downsample=1.0000
  Level 1: 24064 × 54656, downsample=4.0003
  Level 2: 6016 × 13664, downsample=16.0060
  Level 3: 3008 × 6832, downsample=32.0120
  ...
读取成功: (512, 512), 模式: RGB
```

### 3.3.2 边界情况测试

| 场景 | 处理方式 | 结果 |
|------|----------|------|
| 空区域读取 (0×0) | 抛出 ValueError | ✅ 正常 |
| 非法 level (-1) | 抛出 ValueError | ✅ 正常 |
| 非法 level (≥ level_count) | 抛出 ValueError | ✅ 正常 |
| 文件不存在 | 抛出 FileNotFoundError | ✅ 正常 |
| 不支持的格式 | 抛出 RuntimeError | ✅ 正常 |

## 3.4 代码说明

### 3.4.1 SlideReader 关键函数

| 函数 | 入参 | 输出 | 功能 |
|------|------|------|------|
| `__init__` | `slide_path`: WSI 文件路径 | - | 加载切片，解析金字塔结构 |
| `get_info` | - | `dict`: levels/dimensions/downsamples | 获取切片元信息 |
| `read_region` | `x, y, level, width, height` | PIL.Image (RGB) | 读取指定区域并转 RGB |
| `close` | - | - | 释放切片文件句柄 |

### 3.4.2 核心使用示例

```python
from slide_reader import SlideReader

# 1. 加载切片
reader = SlideReader('path/to/slide.tif')

# 2. 获取信息
info = reader.get_info()
print(f"金字塔层级: {info['levels']}")
print(f"Level 0 尺寸: {info['dimensions'][0]}")

# 3. 读取指定区域
region = reader.read_region(
    x=10000, y=50000,   # Level 0 坐标
    level=1,             # 金字塔层级
    width=256, height=256
)

# 4. 保存或处理
region.save('output.png')

# 5. 关闭
reader.close()
```

---

# 4 基于 CLAM 的预处理

## 4.1 CLAM 工具介绍

**CLAM**（Classification of Multiple Instance Learning for pathology）是病理 WSI 分析领域广泛使用的开源框架，其预处理模块提供了以下核心功能：

- **组织前景掩码生成**：自动识别 WSI 中的组织区域与空白背景
- **背景过滤**：基于前景掩码剔除无组织的空白区域
- **滑动窗口切块**：在有效组织区域以固定步长提取 patch
- **patch 导出**：将提取的 patch 保存为 PNG 并生成索引

本预处理模块借鉴 CLAM 的设计思路，独立实现了前景分割、背景去除和切块功能，可直接适配 Camelyon16/17 数据集的 TIF 格式。

## 4.2 关键参数设置

### 4.2.1 切块参数

| 参数 | 值 | 说明 |
|------|----|------|
| `patch_size` | **256** | patch 边长（像素），在指定金字塔层级下 |
| `stride` | **256** | 滑动窗口步长，与 patch_size 相同表示无重叠切块 |
| `level` | **1** | 金字塔层级，Level 1 约对应 20× 放大率 |
| `max_patches_per_slide` | None | 单张切片最多切块数，None 表示不限 |
| `output_mode` | **inline** | 输出模式：inline=边分块边过滤直接存 kept/discarded（单份数据）；save_all=全量 patch 存单一目录；coords_only=不存图像仅输出含坐标名单 CSV |

### 4.2.4 H5 存储参数（可选）

| 参数 | 值 | 说明 |
|------|----|------|
| `save_h5` | False | True 时额外输出 `<slide_id>.h5`（CLAM 兼容 `/coords`） |
| `h5_store_images` | False | True 时把像素写入 `/images`；`coords_only` 模式下不可用 |
| `h5_compression` | gzip | h5 内图像压缩：gzip / lzf / none（仅存像素时生效） |
| `h5_center` | 空 | 多中心标识，预留字段，写入 h5 attrs |

### 4.2.2 前景分割参数

| 参数 | 值 | 说明 |
|------|----|------|
| `white_threshold` | **230** | 灰度均值阈值，低于此值判定为含组织区域 |
| `tissue_threshold` | **0.5** | 组织占比阈值，patch 中组织像素占比 ≥ 此值才保留 |

### 4.2.3 质量筛选参数

| 参数 | 值 | 说明 |
|------|----|------|
| `method` | **combined** | 组织检测方法：gray/otsu/color/combined |
| `min_tissue_ratio` | **0.5** | 保留阈值，组织占比 ≥ 50% 才保留 |
| `s_min` | 0.05 | HSV 饱和度下限 |
| `s_max` | 0.99 | HSV 饱和度上限 |
| `v_min` | 0.10 | HSV 明度下限 |
| `v_max` | 0.88 | HSV 明度上限 |

## 4.3 完整处理流程

```
输入 WSI tif 文件
       │
       ▼
┌─────────────────────┐
│ Step 1: 生成前景掩码 │  灰度阈值法识别组织/背景
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Step 2: 背景去除     │  过滤纯白/低信息量区域
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Step 3: 滑动窗口切块 │  在有效区域提取 256×256 patch
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Step 4: 质量筛选     │  Otsu+HSV 组合法评估组织占比
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Step 5: 保存产物     │  PNG patch + CSV 索引
└─────────────────────┘
```

### 4.3.1 步骤详解

**Step 1：生成组织前景掩码**

```python
def is_foreground(patch, threshold=230):
    """
    粗略前景判定：
    - 空白玻璃背景：灰度均值 > 230（亮白）
    - 组织区域：灰度均值 < 230（经 H&E 染色后偏暗）
    """
    grayscale = patch.convert('L')
    avg_intensity = float(np.mean(np.asarray(grayscale)))
    return avg_intensity < threshold
```

**Step 2：背景去除**

在切块前对每个候选区域进行预过滤，跳过空白背景区域：

```python
# 遍历 WSI 网格位置
for y in range(y0, y0 + h0, step):
    for x in range(x0, x0 + w0, step):
        patch = reader.read_region(x, y, level=level, width=patch_size, height=patch_size)
        if is_foreground(patch):  # 只有前景区域才保留
            # 保存 patch
```

**Step 3：滑动窗口 Patching 切块**

采用无重叠滑动窗口策略：

- 在 Level 0 坐标系下，以 `patch_size × downsample(level)` 为步长移动
- 在指定金字塔层级（默认 Level 1）提取 256×256 的 patch
- 只通过 Step 2 前景筛选的区域才生成 patch

**Step 4：质量筛选**

对所有生成的 patch 进行精细化评估：

```python
def compute_tissue_ratio(pil_img, method='combined'):
    """
    组合法（默认）：
    ratio = 0.5 × (ratio_otsu + ratio_color)
    
    - Otsu: 自适应阈值分割，评估亮度结构
    - HSV: 颜色阈值法，评估染色语义
    """
    otsu_ratio = compute_tissue_ratio_otsu(pil_img)
    color_ratio = compute_tissue_ratio_color(pil_img)
    return (otsu_ratio + color_ratio) / 2.0
```

**Step 5：文件保存与索引**

```python
# 文件命名规则
filename = f"{slide_name}_L{level}_{x}_{y}.png"
# 示例：normal_004_L1_48512_108608.png

# 保存 patch
patch.save(os.path.join(output_dir, filename))

# 记录索引
csv_writer.writerow({
    'slide_name': slide_name,
    'level': level,
    'x_coord': x,
    'y_coord': y,
    'filename': filename,
    'tissue_ratio': ratio
})
```

## 4.4 代码实现说明

### 4.4.1 主处理函数

```python
def create_patches(slide_path, output_dir, patch_size=256, level=1,
                   max_patches=None, region=None):
    """
    对切片切块并保存为 PNG。
    
    参数:
        slide_path: WSI 文件路径 (.tif / .svs)
        output_dir: patch 输出目录
        patch_size: patch 边长（像素，指定 level 下）
        level: 金字塔层级（Level 1 ≈ 20×）
        max_patches: 最多生成的 patch 数量
        region: (x0, y0, w0, h0) 仅在指定区域切块
                坐标为 Level 0 坐标，None 表示整张切片
    
    返回:
        int: 成功生成的 patch 数量
    
    命名规范: 原图名_L层级_x_y.png
    """
    try:
        reader = SlideReader(slide_path)
        slide_name = os.path.splitext(os.path.basename(slide_path))[0]
        os.makedirs(output_dir, exist_ok=True)
        
        info = reader.get_info()
        dims = info['dimensions']
        downs = info['downsamples']
        down = downs[level]
        full_w0, full_h0 = dims[0]
        
        # 确定切块区域
        if region is not None:
            x0, y0, w0, h0 = region
        else:
            x0, y0, w0, h0 = 0, 0, full_w0, full_h0
        
        step = int(patch_size * down)  # Level 0 步长
        
        patch_count = 0
        for y in range(y0, min(y0 + h0, full_h0), step):
            for x in range(x0, min(x0 + w0, full_w0), step):
                patch = reader.read_region(
                    x, y, level=level,
                    width=patch_size, height=patch_size
                )
                if is_foreground(patch):
                    filename = f'{slide_name}_L{level}_{x}_{y}.png'
                    patch.save(os.path.join(output_dir, filename))
                    patch_count += 1
                    if max_patches is not None and patch_count >= max_patches:
                        reader.close()
                        return patch_count
        reader.close()
        return patch_count
    except Exception as e:
        print(f'Error: {e}')
        return 0
```

### 4.4.2 运行命令

```bash
# 方式一：命令行（默认 inline 模式：边分块边过滤，直接存 kept/discarded，单份数据）
python pipeline.py ^
  --slides-dir ./data/wsi ^
  --out-dir ./data/patches ^
  --output-mode inline ^
  --level 1 ^
  --patch-size 256 ^
  --method combined ^
  --min-tissue-ratio 0.5

# 三种输出模式 --output-mode：
#   inline      边分块边过滤，patch 直接存 kept/ 或 discarded/（默认，单份数据）
#   save_all    仅分块，全量 patch 存单一目录 + 白/黑名单 CSV
#   coords_only 不存图像，仅输出含 x/y/level 坐标的白/黑名单 CSV

# 方式二：Python API
from pipeline import PipelineConfig, PreprocessingPipeline

cfg = PipelineConfig(
    slides_dir='./data/wsi',
    out_dir='./data/patches',
    output_mode='inline',
    level=1,
    method='combined',
    min_tissue_ratio=0.5
)
pipe = PreprocessingPipeline(cfg)
manifest = pipe.run()
```

### 4.4.3 输出产物

| 产物 | 格式 | 说明 |
|------|------|------|
| patch 图像 | PNG | 命名格式 `原图名_L层级_x_y.png`；inline 直接存入 kept/discarded（单份），save_all 存单一目录，coords_only 不输出图像 |
| 白名单 | CSV | 保留 patch 列表，含组织占比；coords_only 模式额外含 x/y/level 位置列 |
| 黑名单 | CSV | 丢弃 patch 列表，含组织占比；coords_only 模式额外含 x/y/level 位置列 |
| 可视化拼图 | PNG | 随机抽样缩略图拼图（coords_only 无图像，跳过） |
| manifest | JSON | 全局清单，供下游模块读取 |

---

# 5 预处理实验结果

## 5.1 输出产物清单

### 5.1.1 统计汇总

以 `normal_004.tif` 为测试样本：

| 指标 | 数值 |
|------|------|
| 切片原始尺寸 | 96256 × 218624 像素 |
| 切块层级 | Level 1（20×） |
| Patch 大小 | 256 × 256 |
| **候选 patch 总数** | 200 |
| **有效组织 patch（保留）** | **71** |
| **被过滤的背景 patch（丢弃）** | **129** |
| 有效 patch 占比 | 35.5% |

### 5.1.2 产物文件列表

```
code/data/patches/                  # 运行时输出（交付包中为空，以下为运行产物示例）
├── normal_004/                     # 每张切片一个子目录（inline 模式）
│   ├── kept/                       # 71 张保留 patch
│   │   ├── normal_004_L1_48512_108608.png
│   │   ├── normal_004_L1_48512_109120.png
│   │   ├── ...
│   │   └── normal_004_L1_55680_107072.png
│   ├── discarded/                  # 129 张丢弃 patch
│   │   ├── normal_004_L1_46464_113728.png
│   │   ├── ...
│   ├── whitelist.csv               # 白名单（保留 patch 索引）
│   ├── blacklist.csv               # 黑名单（丢弃 patch 索引）
│   └── sample_preproc.png          # 可视化拼图
└── manifest.json                   # 全局清单（参数 + 各切片状态）
```

### 5.1.3 CSV 索引格式

**whitelist.csv 示例**：

| filename | tissue_ratio |
|----------|-------------|
| normal_004_L1_50560_109632.png | 0.7870 |
| normal_004_L1_49536_109120.png | 0.7862 |
| normal_004_L1_49536_109632.png | 0.7704 |
| ... | ... |

## 5.2 样例展示

### 5.2.1 可视化拼图

`sample_preproc.png` 为随机抽取的 18 张 patch 缩略图拼图（9 张保留 + 9 张丢弃），可直观检查筛选效果。

### 5.2.2 有效组织 patch 示例

组织占比最高的 Top 5：

| Patch 文件名 | 组织占比 | 说明 |
|--------------|----------|------|
| `normal_004_L1_50560_109632.png` | 0.787 | 高组织密度区域 |
| `normal_004_L1_49536_109120.png` | 0.786 | 高组织密度区域 |
| `normal_004_L1_49536_109632.png` | 0.770 | 高组织密度区域 |
| `normal_004_L1_53120_106560.png` | 0.766 | 高组织密度区域 |
| `normal_004_L1_50560_109120.png` | 0.750 | 中高组织密度 |

### 5.2.3 被过滤的背景 patch 示例

组织占比最低的 Top 5（丢弃原因）：

| Patch 文件名 | 组织占比 | 丢弃原因 |
|--------------|----------|----------|
| `normal_004_L1_49536_106560.png` | 0.093 | 大面积空白背景 |
| `normal_004_L1_53632_110144.png` | 0.102 | 边缘稀疏组织 |
| `normal_004_L1_54144_114240.png` | 0.105 | 边缘稀疏组织 |
| `normal_004_L1_52608_109120.png` | 0.110 | 大面积空白背景 |
| `normal_004_L1_51584_108096.png` | 0.122 | 边缘稀疏组织 |

## 5.3 输出数据可用性说明

本预处理模块输出的 patch 数据集**可直接作为步骤2（NMF/GAN 染色标准化）的输入**：

- **patch 图像**：256×256 PNG，已筛选去除空白背景
- **索引 CSV**：记录每个 patch 的坐标信息，便于溯源
- **manifest.json**：供 NMF/GAN 模块自动读取，获取有效 patch 列表

使用方式：
1. 读取 `manifest.json` 获取清单
2. 解析 `whitelist.csv` 获取有效 patch 文件名列表
3. 加载 `kept/` 目录下的 patch 图像
4. 送入 NMF/GAN 染色标准化算法

---

# 6 预处理模块总结

## 6.1 清单

### 6.1.1 预处理报告

- [x] **本文档**：`preprocessing_report.md`（Markdown 格式）
- [x] 核心章节完整覆盖：引言、数据集、读取、CLAM 预处理、实验结果、踩坑问题

### 6.1.2 Python 源代码

| 文件名 | 功能 | 说明 |
|--------|------|------|
| `reorganize_dataset.py` | 数据集目录处理脚本 | 划分 train/val/test |
| `slide_reader.py` | WSI 读取代码（支持 TIF/SVS） | SlideReader 封装类 |
| `patching.py` | CLAM 切块代码 | create_patches 核心函数 |
| `patching_config.yaml` | 参数说明 | 参考基线（代码默认值在 pipeline.py，非运行必需） |
| `filter_patches.py` | 背景去除代码 | 4 种筛选算法 |
| `pipeline.py` | 端到端流水线 | 串联全流程，三种输出模式 |
| `run_preprocessing.py` | CLI 入口 | 命令行运行流水线 |
| `generate_report.py` | 报告生成辅助 | 辅助生成本报告素材 |
| `requirements.txt` | 依赖清单 | pip install 即可 |

### 6.1.3 数据产物（运行后生成，交付包中不包含）

| 产物 | 说明 |
|------|------|
| `code/data/patches/normal_004/kept/` | 有效组织 patch（71 张） |
| `code/data/patches/normal_004/discarded/` | 被过滤的背景 patch（129 张） |
| `code/data/patches/normal_004/whitelist.csv` | patch 索引 CSV（白名单） |
| `code/data/patches/normal_004/blacklist.csv` | patch 索引 CSV（黑名单） |
| `code/data/patches/normal_004/sample_preproc.png` | 可视化拼图 |
| `code/data/patches/manifest.json` | 全局清单（参数 + 各切片状态） |

## 6.2 文件夹结构

```
预处理模块_小组.zip
├── preprocessing_report.md    # 预处理报告（核心交付）
├── code/                      # 全部 Python 源码（运行说明 README 在此目录）
│   ├── reorganize_dataset.py
│   ├── slide_reader.py
│   ├── patching.py
│   ├── patching_config.yaml
│   ├── filter_patches.py
│   ├── pipeline.py
│   ├── run_preprocessing.py
│   ├── generate_report.py
│   ├── requirements.txt
│   ├── data/wsi/              # 运行前把 .tif 切片放这里（空目录已预建）
│   └── data/patches/          # 输出目录（运行时自动创建，交付包中为空）
└── preprocessing_report.md    # 预处理报告（核心交付）
```

**注意**：不包含原始 TIF 大图（体积过大），报告中已说明数据集来源与获取方式。

---

# 附录

## 附录 A：完整核心代码片段

### A.1 WSI 读取核心代码

```python
import openslide
from PIL import Image

class SlideReader:
    def __init__(self, slide_path):
        if not os.path.exists(slide_path):
            raise FileNotFoundError(f"文件不存在: {slide_path}")
        self.slide = openslide.OpenSlide(slide_path)
        self.level_count = self.slide.level_count
        self.level_dimensions = self.slide.level_dimensions
        self.level_downsamples = self.slide.level_downsamples
    
    def read_region(self, x, y, level=0, width=512, height=512):
        if width <= 0 or height <= 0:
            raise ValueError("区域大小必须大于 0")
        if level < 0 or level >= self.level_count:
            raise ValueError(f"level {level} 不存在")
        img = self.slide.read_region(
            (int(x), int(y)), level, (int(width), int(height))
        )
        return img.convert('RGB')
    
    def close(self):
        self.slide.close()
```

### A.2 前景分割核心代码

```python
def is_foreground(patch, threshold=230):
    """灰度均值阈值法判断前景"""
    grayscale = patch.convert('L')
    avg_intensity = float(np.mean(np.asarray(grayscale)))
    return avg_intensity < threshold
```

### A.3 Otsu 大津法核心代码

```python
def compute_tissue_ratio_otsu(pil_img):
    gray = np.asarray(pil_img.convert('L'), dtype=np.uint8)
    if gray.size == 0:
        return 0.0
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    hist /= total
    csum = np.cumsum(hist)
    mgray = np.sum(np.arange(256) * hist)
    mcum = np.cumsum(np.arange(256) * hist)
    denom = csum * (1.0 - csum)
    with np.errstate(divide='ignore', invalid='ignore'):
        between = np.where(denom > 0, 
                          (mgray * csum - mcum) ** 2 / denom, 0.0)
    t = int(np.argmax(between))
    return float(np.sum(gray < t)) / float(gray.size)
```

### A.4 HSV 颜色阈值法核心代码

```python
def compute_tissue_ratio_color(pil_img,
                               s_min=0.05, s_max=0.99,
                               v_min=0.10, v_max=0.88):
    hsv = np.asarray(pil_img.convert('HSV'), 
                     dtype=np.uint8).astype(np.float32)
    if hsv.size == 0:
        return 0.0
    S = hsv[..., 1] / 255.0
    V = hsv[..., 2] / 255.0
    tissue = ((S >= s_min) & (S <= s_max) & 
              (V >= v_min) & (V <= v_max))
    return float(np.sum(tissue)) / float(tissue.size)
```

### A.5 组合法核心代码

```python
def compute_tissue_ratio(pil_img, method='combined'):
    if method == 'otsu':
        return compute_tissue_ratio_otsu(pil_img)
    elif method == 'color':
        return compute_tissue_ratio_color(pil_img)
    elif method == 'combined':
        o = compute_tissue_ratio_otsu(pil_img)
        c = compute_tissue_ratio_color(pil_img)
        return (o + c) / 2.0
    else:
        return compute_tissue_ratio_gray(pil_img)
```

## 附录 B：文件夹目录树

本交付包根目录（即当前文件夹 `data-processing/`）目录树：

```
data-processing/                    # 交付包根目录（本文件夹）
├── code/                           # 全部 Python 源码（运行说明 README 在此目录）
│   ├── reorganize_dataset.py      # 数据集整理
│   ├── slide_reader.py            # WSI 读取
│   ├── patching.py                # 切块（支持逐块回调）
│   ├── patching_config.yaml       # 参数说明（参考基线）
│   ├── filter_patches.py          # 质量筛选
│   ├── pipeline.py                # 流水线（三种输出模式）
│   ├── run_preprocessing.py       # CLI 入口
│   ├── generate_report.py         # 报告生成辅助
│   ├── requirements.txt           # 依赖
│   ├── data/wsi/                  # 运行前把 .tif 切片放这里（空目录已预建）
│   └── data/patches/              # 输出目录（运行时自动创建）
└── preprocessing_report.md         # 本报告
```

运行时数据目录（随包已预建 `code/data/wsi/`、`code/data/patches/` 空目录占位，WSI 大图运行前放入，交付包中均为空）：

```
code/data/wsi/                      # 原始 WSI .tif 大图存放（交付包中为空）
└── normal_004.tif                  # ← 示例：验证切片（不随包分发，自行下载）
code/data/patches/                  # 流水线输出（运行时示例，inline 模式）
├── normal_004/                     # 每张切片一个子目录
│   ├── kept/                       # 保留 patch
│   ├── discarded/                  # 丢弃 patch
│   ├── whitelist.csv               # 白名单
│   ├── blacklist.csv               # 黑名单
│   └── sample_preproc.png          # 可视化拼图
└── manifest.json                   # 全局清单
```

> save_all 模式：patch 平铺存放（无 kept/discarded 子目录）；coords_only 模式：仅 whitelist/blacklist CSV（含 x/y/level 列）与 manifest.json。

## 附录 C：patch 索引 CSV 样例

### C.1 whitelist.csv（白名单片段）

| filename | tissue_ratio |
|----------|-------------|
| normal_004_L1_50560_109632.png | 0.7870 |
| normal_004_L1_49536_109120.png | 0.7862 |
| normal_004_L1_49536_109632.png | 0.7704 |
| normal_004_L1_53120_106560.png | 0.7661 |
| normal_004_L1_50560_109120.png | 0.7500 |
| normal_004_L1_50048_109632.png | 0.7301 |
| normal_004_L1_50048_109120.png | 0.7280 |
| normal_004_L1_55680_107072.png | 0.7181 |
| ... | ... |

### C.2 blacklist.csv（黑名单片段）

| filename | tissue_ratio |
|----------|-------------|
| normal_004_L1_49536_106560.png | 0.0925 |
| normal_004_L1_53632_110144.png | 0.1019 |
| normal_004_L1_54144_114240.png | 0.1052 |
| normal_004_L1_52608_109120.png | 0.1096 |
| normal_004_L1_51584_108096.png | 0.1221 |
| ... | ... |

### C.3 coords_only 模式的 CSV 列结构

不输出图像时，CSV 在上表两列基础上额外增加 `x, y, level` 三列（x/y 为 Level 0 坐标），可按坐标重新切块定位：

| filename | tissue_ratio | x | y | level |
|----------|-------------|---|---|-------|
| normal_004_L1_50560_109632.png | 0.7870 | 50560 | 109632 | 1 |
| normal_004_L1_49536_106560.png | 0.0925 | 49536 | 106560 | 1 |

---

> **报告撰写人**：预处理模块小组  
> **日期**：2026-08-22  
> **数据集来源**：https://camelyon17.grand-challenge.org/Data/
