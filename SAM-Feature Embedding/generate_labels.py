"""将共享聚类类别映射回原区域，导出与当前预训练H5格式一致的伪标签。"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters_file", type=Path,
                        default=FOLDER / "outputs/kmeans_full_raw_k10.h5")
    parser.add_argument("--mask_dir", type=Path,
                        help="默认使用特征提取时记录的掩码目录")
    parser.add_argument("--output_dir", type=Path,
                        default=ROOT / "outputs/FLARE_pseudo_semantic_masks")
    args = parser.parse_args()
    with h5py.File(args.clusters_file, "r") as clusters:
        mask_dir = args.mask_dir or Path(clusters.attrs["mask_dir"])
        if (args.output_dir / "data").resolve() == mask_dir.resolve():
            parser.error("输出目录不能覆盖原始掩码目录")
        names = clusters["slice_names"].asstr()[:]
        region_ids = clusters["region_ids"][:]
        labels = clusters["region_ids_new"][:] + 1
        num_classes = int(clusters.attrs["num_clusters"])

    # 提取阶段逐片追加，同一张切片的所有区域在文件中连续存放。
    starts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
    ends = np.r_[starts[1:], len(names)]
    data_dir = args.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for start, end in tqdm(zip(starts, ends), total=len(starts), desc="导出伪语义标签"):
        name = names[start]
        with h5py.File(mask_dir / name, "r") as source:
            masks = source["masks"][:]
            lookup = np.full(int(masks.max()) + 1, -1, dtype=np.int32)
            lookup[region_ids[start:end]] = labels[start:end]
            semantic = np.full(masks.shape, -1, dtype=np.int32)
            valid = masks >= 0
            semantic[valid] = lookup[masks[valid]]
            with h5py.File(data_dir / name, "w") as output:
                source.copy("image", output)
                output.create_dataset("masks", data=semantic, compression="gzip")
                for key, value in source.attrs.items():
                    output.attrs[key] = value
                # 当前训练读取标签后减1，因此导出1～K，类别0不被当成背景。
                output.attrs["num_classes"] = num_classes
                output.attrs["label_offset"] = 1
                output.attrs["clusters_file"] = str(args.clusters_file.resolve())
        exported.append(name)

    (args.output_dir / "train_slices.list").write_text("\n".join(exported) + "\n")
    print(f"已导出{len(exported)}张切片，标签1～{num_classes}：{args.output_dir}")


if __name__ == "__main__":
    main()
