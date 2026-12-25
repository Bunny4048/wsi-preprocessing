import os
import numpy as np
from PIL import Image
from slide_reader import SlideReader


def is_foreground(patch, threshold=230):
    """粗略前景判定：平均亮度低于阈值视为含组织（空白背景平均亮度偏高）。"""
    grayscale = patch.convert('L')
    avg_intensity = float(np.mean(np.asarray(grayscale)))
    return avg_intensity < threshold


def create_patches(slide_path, output_dir, patch_size=256, level=0,
                   max_patches=None, region=None, on_patch=None):
    """
    对切片切块并保存为 PNG。

    参数:
        slide_path: 切片路径
        output_dir: patch 输出目录
        patch_size: 块大小（指定 level 下的像素，如 256）
        level: 金字塔层级（读取分辨率）
        max_patches: 最多生成多少块（None 表示不限，整张切完）
        region: (x0, y0, w0, h0) 仅在该 level0 坐标区域切块，None 表示整张
        on_patch: 可选逐块回调 on_patch(patch_filename, x, y, patch)，返回值决定落盘位置：
            - None  → 按默认路径保存到 output_dir/patch_filename
            - False → 跳过保存（回调自行处理，或无需输出图像，如仅记录坐标）
            - str/Path → 保存到该路径（如边分块边过滤时直接存入 kept/discarded）
          不传回调时保持原有行为（全部存 output_dir）。
    坐标映射: read_region 的 (x,y) 使用 level0 坐标；
             为使 level 下切块不重叠，level0 步长 = patch_size × downsample(level)
    命名规范: 原图像名_L层级_x_y.png  (x,y 为 level0 坐标)
    """
    try:
        reader = SlideReader(slide_path)
        slide_name = os.path.splitext(os.path.basename(slide_path))[0]
        os.makedirs(output_dir, exist_ok=True)

        info = reader.get_info()
        dims = info['dimensions']
        downs = info['downsamples']
        down = downs[level]
        full_w0, full_h0 = dims[0]  # level0 全尺寸

        if region is not None:
            x0, y0, w0, h0 = region
        else:
            x0, y0, w0, h0 = 0, 0, full_w0, full_h0

        step = int(patch_size * down)  # level0 步长，保证 level 下无重叠

        patch_count = 0
        for y in range(y0, min(y0 + h0, full_h0), step):
            for x in range(x0, min(x0 + w0, full_w0), step):
                patch = reader.read_region(
                    x, y, level=level,
                    width=patch_size, height=patch_size
                )
                if is_foreground(patch):
                    patch_filename = f'{slide_name}_L{level}_{x}_{y}.png'
                    if on_patch is None:
                        patch.save(os.path.join(output_dir, patch_filename))
                    else:
                        target = on_patch(patch_filename, x, y, patch)
                        if target is False:
                            pass                      # 回调自行处理/无需落盘
                        elif target is None:
                            patch.save(os.path.join(output_dir, patch_filename))
                        else:
                            patch.save(str(target))   # 存到回调指定路径
                    patch_count += 1
                    if max_patches is not None and patch_count >= max_patches:
                        reader.close()
                        return patch_count
        reader.close()
        return patch_count
    except Exception as e:
        print(f'Error: {e}')
        return 0


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='对切片切块生成 patch PNG')
    parser.add_argument('slide_path')
    parser.add_argument('output_dir')
    parser.add_argument('--patch-size', type=int, default=256)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--max-patches', type=int, default=None)
    args = parser.parse_args()

    n = create_patches(args.slide_path, args.output_dir,
                       patch_size=args.patch_size, level=args.level,
                       max_patches=args.max_patches)
    print(f'生成 patch: {n}')
