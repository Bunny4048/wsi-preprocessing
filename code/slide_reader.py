import os
from PIL import Image

# 加载 OpenSlide DLL
# 优先级：环境变量 OPENSLIDE_PATH > pip 安装的 openslide-bin（已自动注册 DLL）
# 若未设置环境变量，则直接 import（依赖 openslide-bin 包提供的 DLL）
OPENSLIDE_PATH = os.environ.get("OPENSLIDE_PATH", "")

if OPENSLIDE_PATH and os.path.isdir(OPENSLIDE_PATH):
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(OPENSLIDE_PATH)
    os.environ["PATH"] = OPENSLIDE_PATH + os.pathsep + os.environ.get("PATH", "")

import openslide


class SlideReader:
    """
    SVS/TIF病理切片读取封装类
    """

    def __init__(self, slide_path):
        """
        初始化切片
        """

        if not os.path.exists(slide_path):
            raise FileNotFoundError(
                f"文件不存在: {slide_path}"
            )

        try:
            self.slide = openslide.OpenSlide(slide_path)

        except Exception as e:
            raise RuntimeError(
                f"无法打开切片文件: {e}"
            )


        # 获取金字塔层级
        self.level_count = self.slide.level_count

        self.level_dimensions = (
            self.slide.level_dimensions
        )

        self.level_downsamples = (
            self.slide.level_downsamples
        )


    def get_info(self):
        """
        获取切片基本信息
        """

        return {
            "levels": self.level_count,
            "dimensions": self.level_dimensions,
            "downsamples": self.level_downsamples
        }


    def read_region(
            self,
            x,
            y,
            level=0,
            width=512,
            height=512
    ):
        """
        读取指定区域

        参数:
        x,y:
            level0坐标

        level:
            金字塔层级

        width,height:
            输出大小
        """

        # 空区域检查

        if width <= 0 or height <= 0:
            raise ValueError(
                "读取区域大小必须大于0"
            )


        if level < 0 or level >= self.level_count:
            raise ValueError(
                "level不存在"
            )


        try:

            img = self.slide.read_region(
                (int(x), int(y)),
                level,
                (int(width), int(height))
            )

            # 转RGB
            img = img.convert("RGB")

            return img


        except Exception as e:

            raise RuntimeError(
                f"读取区域失败: {e}"
            )


    def close(self):

        self.slide.close()



if __name__ == "__main__":

    print(
        "SlideReader模块加载成功"
    )