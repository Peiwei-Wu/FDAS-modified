"""用完整迭代的KMeans聚类SAM区域特征，可选逐区域L2归一化。"""

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

FOLDER = Path(__file__).resolve().parent
FEATURE_PATH = FOLDER / "outputs/features.h5"
NUM_CLUSTERS = 10  # 全数据共享10个伪类别，不要求每张切片都出现全部类别。
SEED = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=int, default=NUM_CLUSTERS, help="共享伪类别数")
    parser.add_argument("--l2", action="store_true", help="聚类前将每个区域向量归一化为单位长度")
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    transform = "l2" if args.l2 else "raw"
    save_path = args.output or args.features.parent / f"kmeans_full_{transform}_k{args.clusters}.h5"
    if save_path.exists():
        parser.error(f"结果已存在，请先改名保存旧结果：{save_path}")

    # 等提取结束后再运行；只读输入文件，不修改已有特征和掩码。
    with h5py.File(args.features, "r") as source:
        count = int(source.attrs.get("saved_rows", len(source["features"])))
        if not 1 <= args.clusters <= count:
            parser.error(f"簇数必须在1到已保存区域数{count}之间")
        # 原始区域特征直接参与完整拟合，copy_x=False减少一份内存拷贝。
        features = source["features"][:count]
        if args.l2:
            features = normalize(features, copy=False)
        model = KMeans(n_clusters=args.clusters, random_state=SEED, n_init=10,
                       max_iter=300, tol=1e-4, algorithm="lloyd", copy_x=False)
        print(f"读取{count}个区域，K={args.clusters}，特征={transform}，10次初始化；仅使用CPU。", flush=True)
        started = perf_counter()
        labels = model.fit_predict(features)
        elapsed = perf_counter() - started
        counts = np.bincount(labels, minlength=args.clusters)

        # 三个编号字段保持输入行序，供标签图导出时逐区域映射。
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(save_path, "x") as output:
            output.create_dataset("slice_names", data=source["slice_names"][:count], dtype=h5py.string_dtype())
            output.create_dataset("region_ids", data=source["region_ids"][:count], dtype="int32")
            output.create_dataset("region_ids_new", data=labels, dtype="int32")

            # 新编号0～K-1均为普通伪类别，不强制每张图的区域各属不同类。
            output.create_dataset("cluster_centers", data=model.cluster_centers_)
            output.create_dataset("cluster_counts", data=counts)
            output.attrs["source_file"] = str(args.features.resolve())
            output.attrs["mask_dir"] = source.attrs.get("mask_dir", "")
            output.attrs["num_clusters"] = args.clusters
            output.attrs["num_regions"] = count
            output.attrs["random_seed"] = SEED
            output.attrs["method"] = "KMeans; full fit; 10 initializations"
            output.attrs["feature_transform"] = "l2; per-region unit norm" if args.l2 else "none; raw regional features"
            output.attrs["n_init"] = model.n_init
            output.attrs["max_iter"] = model.max_iter
            output.attrs["tol"] = model.tol
            output.attrs["n_iter"] = model.n_iter_
            output.attrs["inertia"] = model.inertia_
            output.attrs["fit_seconds"] = elapsed

    print(f"最佳初始化迭代{model.n_iter_}次，惯性={model.inertia_:.3f}，用时{elapsed:.1f}秒。", flush=True)
    print(f"各簇区域数：{counts.tolist()}", flush=True)
    print(f"结果已另存：{save_path}", flush=True)


if __name__ == "__main__":
    main()
