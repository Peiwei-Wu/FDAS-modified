"""共享伪类别引导的融合与双来源区域对比。"""

import random

import torch
import torch.nn.functional as F


def sam_fusion(images, masks, case_ids, mask_ratio, num_classes):
    # 全batch共用一组全局类别；K=24、ratio=0.7时替换17类。
    selected = torch.randperm(num_classes, device=masks.device)[:round(num_classes * mask_ratio)]
    donor_mask = torch.isin(masks, selected).unsqueeze(1)
    donor = torch.tensor([
        random.choice([j for j, case in enumerate(case_ids) if case != host])
        for host in case_ids
    ], device=images.device)
    fused = torch.where(donor_mask, images[donor], images)
    return fused, donor_mask, donor


def masked_pool(features, masks):
    """用原像素覆盖率加权池化；剩余的全部类别共同产生一个向量。"""
    weights = F.interpolate(masks[:, None].to(features.dtype),
                            size=features.shape[-2:], mode='area')
    areas = weights.sum(dim=(2, 3))
    vectors = (features * weights).sum(dim=(2, 3)) / areas.clamp_min(1e-6)
    return vectors, areas[:, 0] > 0


def dual_source_loss(original, fused, masks, donor_mask, donor, temperature=0.1):
    mixed = donor_mask[:, 0]
    source_masks = torch.stack([
        (~mixed) & (masks >= 0),
        mixed & (masks[donor] >= 0),
    ], dim=1)
    losses, counts, negative_count = [], [0, 0], 0

    for i, donor_i in enumerate(donor.tolist()):
        for source, source_i in enumerate((i, donor_i)):
            region = source_masks[i, source]
            classes = torch.unique(masks[source_i][region])
            if classes.numel() == 0:
                continue

            # 每张原图排除重叠类别，剩余区域整体池化；A、B也参与候选。
            negative_masks = (masks >= 0) & ~torch.isin(masks, classes)
            negatives, valid = masked_pool(original, negative_masks)
            if not valid.any():
                continue
            anchor, _ = masked_pool(fused[i:i + 1], region[None])
            positive, _ = masked_pool(original[source_i:source_i + 1], region[None])
            keys = torch.cat([positive, negatives[valid]], dim=0)
            logits = (F.normalize(anchor, dim=-1) @ F.normalize(keys, dim=-1).T)[0] / temperature
            losses.append(-F.log_softmax(logits, dim=0)[0])
            counts[source] += 1
            negative_count += int(valid.sum().item())

    # 有效anchor等权平均；无有效对比时仍返回与网络相连的零损失。
    loss = torch.stack(losses).mean() if losses else (original.sum() + fused.sum()) * 0
    stats = {'a_anchors': counts[0], 'b_anchors': counts[1],
             'mean_negatives': negative_count / len(losses) if losses else 0.0}
    return loss, stats
