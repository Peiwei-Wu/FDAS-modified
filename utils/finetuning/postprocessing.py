"""统一管理验证集规则和各数据集的固定后处理。
新增：肾脏最大连通域 + Z方向短断裂填补。
"""

import numpy as np
from scipy import ndimage

BTCV_SOLITARY = [2, 3, 4, 5, 7, 8, 9, 11, 12, 13]  # 右肾、左肾、胆囊、食管、胃、主动脉、下腔静脉、胰腺、左右肾上腺


def apply_postprocessing(prediction, rules, kidney_labels=None, direction=None):
    result = prediction.copy()

    # 针对BTCV，划分左右肾
    if kidney_labels:
        # 完整三维图像按左右半幅重分肾标签；SimpleITK物理X正方向为患者左侧。
        right_label, left_label = kidney_labels
        direction = np.asarray(direction if direction is not None else np.eye(3)).reshape(3, 3)
        axis = int(np.abs(direction[0]).argmax())
        array_axis = 2 - axis  # ITK的XYZ对应numpy的ZYX。
        shape = [1, 1, 1]
        shape[array_axis] = result.shape[array_axis]
        left_side = np.arange(shape[array_axis]) >= shape[array_axis] / 2
        if direction[0, axis] < 0:
            left_side = ~left_side
        kidneys = np.isin(result, kidney_labels)
        labels = np.where(left_side.reshape(shape), left_label, right_label)
        result[kidneys] = np.broadcast_to(labels, result.shape)[kidneys]

    # 不同数据集，不同器官进行三维连通域处理
    for classes in rules:
        mask = np.isin(result, classes)
        components, count = ndimage.label(mask)  # 3D六邻域，和nnU-Net默认一致。
        if count > 1:
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            result[mask & (components != sizes.argmax())] = 0

    return result


def components(prediction, classes, connectivity, min_fraction=None):
    """保留指定类别的最大连通域（或占比≥min_fraction的连通域）。

    Args:
        prediction: 分割结果
        classes: 要处理的标签列表
        connectivity: 邻域连接数（1=6邻域，3=26邻域）
        min_fraction: 若为None则只保留最大块；否则保留体素数≥max*min_fraction的块
    """
    result = prediction.copy()
    structure = ndimage.generate_binary_structure(3, connectivity)
    for label in classes:
        mask = result == label
        component_map, count = ndimage.label(mask, structure=structure)
        if count < 2:
            continue
        sizes = np.bincount(component_map.ravel())
        sizes[0] = 0
        if min_fraction is None:
            keep = np.zeros(len(sizes), dtype=bool)
            keep[sizes.argmax()] = True
        else:
            keep = sizes >= max(2, sizes.max() * min_fraction)
            keep[0] = False
        result[mask & ~keep[component_map]] = 0
    return result


def morphology_into_background(prediction, classes, structure=None):
    """用闭运算或填孔向背景填补，不覆盖其他器官。

    Args:
        prediction: 分割结果
        classes: 要处理的标签列表，优先级从前到后
        structure: 形态学结构元素。若为None则用fill_holes（3D球形）；
                  否则用binary_closing（例如(3,1,1)用于Z方向填补）
    """
    additions = np.zeros(prediction.shape, dtype=np.uint8)
    for label in classes:
        mask = prediction == label
        bounds = ndimage.find_objects(mask.astype(np.uint8), max_label=1)[0]
        if bounds is None:
            continue
        pad = (1, 1, 1) if structure is None else tuple(size // 2 for size in structure.shape)
        region = tuple(
            slice(max(0, bound.start - margin), min(length, bound.stop + margin))
            for bound, margin, length in zip(bounds, pad, prediction.shape)
        )
        local_mask = mask[region]
        changed = ndimage.binary_fill_holes(local_mask) if structure is None else ndimage.binary_closing(local_mask, structure=structure) | local_mask
        local_additions = additions[region]
        add = changed & (prediction[region] == 0) & (local_additions == 0)
        local_additions[add] = label
    result = prediction.copy()
    result[additions > 0] = additions[additions > 0]
    return result


def btcv_postprocessing(prediction, direction=None):
    """BTCV和BTCV8：纠正左右肾，再过滤脾、肝的最大三维连通域。"""
    return apply_postprocessing(prediction, [[1], [6]], [2, 3], direction)


def btcv_postprocessing_enhanced(prediction, direction=None):
    """BTCV和BTCV8增强版：原有处理 + 肾脏最大连通域 + Z方向短断裂填补。

    处理顺序：
    1. 纠正左右肾标签，脾肝最大连通域过滤（原有）
    2. 左右肾各保留最大三维连通域（6邻域）
    3. 指定器官做Z方向3×1×1闭运算填补短断裂
    """
    prediction = btcv_postprocessing(prediction, direction)
    prediction = components(prediction, [2, 3], connectivity=1)
    prediction = morphology_into_background(
        prediction, BTCV_SOLITARY, np.ones((3, 1, 1), dtype=bool)
    )
    return prediction


def get_fixed_postprocessing(dataset):
    if dataset in ("BTCV", "BTCV8"):
        return btcv_postprocessing_enhanced
    return None


def select_postprocessing(cases, num_classes):
    """cases来自最佳权重的验证预测；绝不通过测试标签选择规则。"""
    predictions = [item[1] for item in cases]
    labels = [item[2] for item in cases]
    def mean_dice(volumes):
        scores = np.full((len(volumes), num_classes-1), np.nan)
        for i, (prediction, label) in enumerate(zip(volumes, labels)):
            for c in range(1, num_classes):
                p, t = prediction == c, label == c
                denominator = p.sum() + t.sum()
                if denominator:
                    scores[i, c-1] = 2 * np.count_nonzero(p & t) / denominator
        return np.array([column[np.isfinite(column)].mean() if np.isfinite(column).any() else np.nan
                         for column in scores.T])
    baseline = mean_dice(predictions)
    rules, report = [], []
    groups = [list(range(1, num_classes))] + [[c] for c in range(1, num_classes)]
    for classes in groups:
        candidate = [apply_postprocessing(p, [classes]) for p in predictions]
        scores = mean_dice(candidate)
        if len(classes) > 1:
            accepted = np.nanmean(scores) > np.nanmean(baseline) and not np.any(scores < baseline)
        else:
            accepted = scores[classes[0]-1] > baseline[classes[0]-1]
        report.append(dict(classes=classes, accepted=bool(accepted),
                           mean_before=float(np.nanmean(baseline)), mean_after=float(np.nanmean(scores))))
        if accepted:
            rules.append(classes)
            predictions, baseline = candidate, scores
    return {"rules": rules, "validation_cases": [item[0] for item in cases], "comparisons": report}
