"""参考ALPS：冻结SAM编码器，对已有掩码中的每个区域提取平均特征。"""

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent
sys.path.insert(0, str(ROOT))
from segment_anything import SamPredictor, sam_model_registry

NUM_SLICES = -1  # -1表示全部，已完成的切片自动跳过。
MASK_DIR = ROOT / "outputs/FLARE_pre_processed_masks/data"
CHECKPOINT = ROOT / "pretrained_model/sam_vit_h.pth"
SAVE_PATH = FOLDER / "outputs/features.h5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_slices", type=int, default=NUM_SLICES,
                        help="按顺序补齐前N张切片，-1表示全部")
    parser.add_argument("--mask_dir", type=Path, default=MASK_DIR)
    parser.add_argument("--image_dir", type=Path,
                        help="可选：生成SAM掩码时的0～255原始H5图像目录")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--model_type", choices=("vit_h", "vit_l", "vit_b"), default="vit_h")
    parser.add_argument("--output", type=Path, default=SAVE_PATH)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = (args.mask_dir.parent / "train_slices.list").read_text().splitlines()
    names = [name if name.endswith(".h5") else name + ".h5" for name in names if name]
    # 病例内按0、1、2……排序，而不是字符串顺序0、1、10……。
    names.sort(key=lambda name: (name.rsplit("_slice", 1)[0],
                                 int(Path(name).stem.rsplit("_slice", 1)[1])))
    if args.num_slices != -1:
        names = names[:args.num_slices]
    device = args.device
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "checkpoint": str(args.checkpoint.resolve()), "model_type": args.model_type,
        "mask_dir": str(args.mask_dir.resolve()),
        "image_dir": str(args.image_dir.resolve()) if args.image_dir else "",
        "image_preprocess": "original uint8" if args.image_dir else "per-slice min-max to uint8",
        "precision": "float32; TF32 disabled",
    }

    # a表示继续追加；每次都使用同一个文件，不另建一份重复结果。
    with h5py.File(args.output, "a") as output, torch.inference_mode():
        # 三个数据集逐行对应；逐片追加，不把全部向量堆在内存里。
        vectors = output.require_dataset("features", (0, 256), maxshape=(None, 256), dtype="float32")
        sources = output.require_dataset("slice_names", (0,), maxshape=(None,), dtype=h5py.string_dtype())
        labels = output.require_dataset("region_ids", (0,), maxshape=(None,), dtype="int32")
        # 中断时可能只写完了一部分；仅保留上次完整保存的切片。
        saved_rows = int(output.attrs.get("saved_rows", len(vectors)))
        if saved_rows and any(output.attrs.get(key) != value for key, value in settings.items()):
            parser.error("续跑的数据目录或SAM配置与已有特征不一致，请使用新的--output")
        output.attrs["saved_rows"] = saved_rows
        for dataset in (vectors, sources, labels):
            dataset.resize(saved_rows, axis=0)
        done = set()
        for start in range(0, saved_rows, 65536):
            done.update(sources.asstr()[start:min(start + 65536, saved_rows)])
        pending = [name for name in names if name not in done]
        print(f"目标{len(names)}张，已完成{len(names) - len(pending)}张，待提取{len(pending)}张", flush=True)
        print(f"保存位置：{args.output}", flush=True)
        if not pending:
            return

        # 有未完成切片才加载SAM；只提特征，不重新运行自动分割。
        sam = sam_model_registry[args.model_type](checkpoint=str(args.checkpoint)).to(device)
        sam.eval().requires_grad_(False)
        predictor = SamPredictor(sam)
        output.attrs.update(settings)
        output.attrs["preprocess"] = "SAM official, float32; mean pooling; no L2 normalization"
        for name in tqdm(pending, desc="提取区域特征", unit="slice"):
            with h5py.File(args.mask_dir / name, "r") as source:
                image = source["image"][:]
                masks = source["masks"][:]
            if args.image_dir:
                with h5py.File(args.image_dir / name, "r") as source:
                    image = source["image"][:]
            elif image.dtype != np.uint8:
                # 当前H5保存的是标准化CT，逐片映射到SAM所需的0～255。
                image = image.astype(np.float32)
                image = np.rint((image - image.min()) / max(float(np.ptp(image)), 1e-6) * 255)
            image = image.astype(np.uint8)
            rgb = np.repeat(image[..., None], 3, axis=2)

            # 官方接口完成输入预处理；将256×64×64特征对齐到掩码尺寸。
            predictor.set_image(rgb)
            feature = F.interpolate(predictor.get_image_embedding(), size=masks.shape,
                                    mode="bilinear", align_corners=False)[0]
            # 每个实际区域得到一个256维向量，保留原编号，不强行补成10个。
            ids = np.unique(masks[masks >= 0])
            mask_tensor = torch.from_numpy(masks).to(device)
            pooled = torch.stack([feature[:, mask_tensor == int(i)].mean(dim=1) for i in ids])

            start, end = len(vectors), len(vectors) + len(ids)
            for dataset, values in ((vectors, pooled.cpu().numpy()), (sources, [name] * len(ids)), (labels, ids)):
                dataset.resize(end, axis=0)
                dataset[start:end] = values
            # 先完整写入三个数据集，再记录完成位置；不用维护第二份TXT。
            output.flush()
            output.attrs["saved_rows"] = end
            output.flush()
            done.add(name)
            predictor.reset_image()
        output.attrs["num_slices"] = len(done)
        print(f"累计保存{len(done)}张切片、{len(vectors)}个256维区域向量：{args.output}", flush=True)


if __name__ == "__main__":
    main()
