from pathlib import Path
import shutil
import random

ROOT = Path(r"E:/camelyon_workspace")
RAW_ROOT = ROOT / "raw_subset"
TARGET_ROOT = ROOT / "formatted_data"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

def create_split_dirs(base_path):
    for subdir in ["train", "val", "test"]:
        (base_path / subdir / "images").mkdir(parents=True, exist_ok=True)
        (base_path / subdir / "masks").mkdir(parents=True, exist_ok=True)

def split_files(file_list):
    random.shuffle(file_list)
    total = len(file_list)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)
    train = file_list[:train_end]
    val = file_list[train_end:val_end]
    test = file_list[val_end:]
    return train, val, test

def copy_files(file_list, src_img_dir, src_mask_dir, dst_dir):
    for stem in file_list:
        # 兼容两种图像后缀
        for ext in [".svs", ".tif"]:
            img_src = src_img_dir / f"{stem}{ext}"
            if img_src.exists():
                img_dst = dst_dir / "images" / img_src.name
                if not img_dst.exists():
                    try:
                        shutil.copy2(img_src, img_dst)
                    except:
                        pass
        mask_src = src_mask_dir / f"{stem}_mask.tif"
        mask_dst = dst_dir / "masks" / f"{stem}_mask.tif"
        if mask_src.exists() and not mask_dst.exists():
            try:
                shutil.copy2(mask_src, mask_dst)
            except:
                pass

def process_dataset(dataset_name):
    src_img = RAW_ROOT / dataset_name / "images"
    src_mask = RAW_ROOT / dataset_name / "masks"
    dst_root = TARGET_ROOT / dataset_name
    create_split_dirs(dst_root)

    # 同时读取svs、tif
    file_stems = set()
    for ext in ["*.svs","*.tif"]:
        for f in src_img.glob(ext):
            file_stems.add(f.stem)
    stems = sorted(list(file_stems))
    print(f"{dataset_name} 切片总数：{len(stems)}")
    train_stems, val_stems, test_stems = split_files(stems)

    copy_files(train_stems, src_img, src_mask, dst_root / "train")
    copy_files(val_stems, src_img, src_mask, dst_root / "val")
    copy_files(test_stems, src_img, src_mask, dst_root / "test")
    return len(train_stems), len(val_stems), len(test_stems)

def statistic():
    print("\n数据集统计")
    for name in ["camelyon16", "camelyon17"]:
        base = TARGET_ROOT / name
        if not base.exists():
            continue
        train_num = len(list((base / "train" / "images").glob("*")))
        val_num = len(list((base / "val" / "images").glob("*")))
        test_num = len(list((base / "test" / "images").glob("*")))
        print(f"{name}/train 图像数量：{train_num}")
        print(f"{name}/val 图像数量：{val_num}")
        print(f"{name}/test 图像数量：{test_num}")

if __name__ == "__main__":
    random.seed(42)
    process_dataset("camelyon16")
    process_dataset("camelyon17")
    statistic()
    print("数据集整理完成")
