"""共享伪语义恢复、图像重建和双来源区域对比预训练。"""

import argparse
import configparser
import csv
from datetime import datetime
import json
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from network.unet import UNet
from utils import losses
from utils.dataloader import Pretrain_Datasets
from utils.parse_config import parse_value_from_string
from utils.pretraining import dual_source_loss, sam_fusion


def get_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', default='./config/config.cfg')
    cli_args, _ = config_parser.parse_known_args(argv)
    config = configparser.ConfigParser()
    with open(cli_args.config) as file:
        config.read_file(file)
    parser = argparse.ArgumentParser(parents=[config_parser])
    for key, value in config['pre_trian'].items():
        value = parse_value_from_string(value)
        parser.add_argument('--' + key, default=value, type=type(value))
    return parser.parse_args(argv)


def train(args, snapshot_path, train_set):
    device = torch.device(args.device)
    model = UNet(in_chns=args.channel_num, num_class_seg=args.sam_seg_class,
                 num_class_recon=args.recon_class_num, pre_train=True).to(device)
    trainloader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == 'cuda', drop_last=True)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.999))
    dice_loss = losses.DiceLoss(args.sam_seg_class)
    mse_loss = nn.MSELoss()

    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(os.path.join(snapshot_path, 'iteration_loss.csv'), 'w', newline='', buffering=1) as step_file, \
         open(os.path.join(snapshot_path, 'epoch_loss.csv'), 'w', newline='', buffering=1) as epoch_file:
        step_writer, epoch_writer = csv.writer(step_file), csv.writer(epoch_file)
        metrics = ['loss', 'skd_loss', 'recon_loss', 'contrast_loss',
                   'replace_ratio', 'a_anchors', 'b_anchors', 'mean_negatives']
        step_writer.writerow(['epoch', 'iteration', *metrics, 'lr'])
        epoch_writer.writerow(['run', 'epoch', 'iteration', 'samples', *metrics])
        logging.info('Loss CSV run: %s, directory: %s', run_id, snapshot_path)

        iter_num = 0
        epoch_num = 0
        display_epochs = (args.max_iterations + len(trainloader) - 1) // len(trainloader)
        while iter_num < args.max_iterations:
            epoch_losses, epoch_samples = np.zeros(len(metrics)), 0
            progress = tqdm(total=min(len(trainloader), args.max_iterations - iter_num),
                            desc=f'Epoch {epoch_num + 1}/{display_epochs}', dynamic_ncols=True,
                            disable=not sys.stderr.isatty())
            for sampled_batch in trainloader:
                case_ids = sampled_batch['case_id']
                if len(set(case_ids)) < 2:
                    continue
                image_batch = sampled_batch['image'].to(device)
                mask_gt = sampled_batch['mask_gt'].to(device)
                fused, donor_mask, donor = sam_fusion(
                    image_batch, mask_gt, case_ids, args.mask_ratio, args.sam_seg_class)

                fused_features, recon_img, seg_logits = model(fused)
                _, original_features = model.encoder(image_batch)
                contrast_loss, contrast_stats = dual_source_loss(
                    original_features, fused_features, mask_gt, donor_mask, donor, args.temperature)

                # 恢复目标始终为A；Dice的预测和目标同时屏蔽身体外-1。
                valid = (mask_gt >= 0).unsqueeze(1)
                prob = seg_logits.softmax(dim=1) * valid
                target = F.one_hot(mask_gt.clamp_min(0), args.sam_seg_class).permute(0, 3, 1, 2)
                target = target.to(prob.dtype) * valid
                skd_loss = dice_loss(prob, target)
                recon_loss = mse_loss(recon_img, image_batch)
                loss = skd_loss + recon_loss + args.alpha * contrast_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                used_lr = optimizer.param_groups[0]['lr']
                next_lr = args.base_lr * (1.0 - iter_num / args.max_iterations) ** 0.9
                for group in optimizer.param_groups:
                    group['lr'] = next_lr

                iter_num += 1
                values = [loss.item(), skd_loss.item(), recon_loss.item(), contrast_loss.item()]
                body_area = (mask_gt >= 0).sum(dim=(1, 2))
                replace_ratio = (donor_mask[:, 0].sum(dim=(1, 2)) / body_area.clamp_min(1)).mean().item()
                values += [replace_ratio, contrast_stats['a_anchors'],
                           contrast_stats['b_anchors'], contrast_stats['mean_negatives']]
                epoch_losses += np.asarray(values) * image_batch.shape[0]
                epoch_samples += image_batch.shape[0]
                step_writer.writerow([epoch_num + 1, iter_num, *values, used_lr])
                progress.set_postfix(loss=f'{values[0]:.4f}', skd=f'{values[1]:.4f}', refresh=False)
                progress.update(1)

                if not sys.stderr.isatty() and (iter_num % 100 == 0 or iter_num == 1):
                    logging.info('Epoch %d/%d iteration %d/%d loss: %.4f SKD: %.4f',
                                 epoch_num + 1, display_epochs, iter_num,
                                 args.max_iterations, values[0], values[1])
                if iter_num % args.save_interval == 0 or iter_num >= args.max_iterations:
                    checkpoint = os.path.join(snapshot_path, f'iter_{iter_num}.pth')
                    torch.save(model.state_dict(), checkpoint)
                    logging.info('Saved checkpoint: %s', checkpoint)
                if iter_num >= args.max_iterations:
                    break

            progress.close()
            epoch_num += 1
            if epoch_samples == 0:
                continue
            means = epoch_losses / epoch_samples
            epoch_writer.writerow([run_id, epoch_num, iter_num, epoch_samples, *means])
            logging.info('Epoch %d/%d mean loss: %.4f SKD: %.4f recon: %.4f contrast: %.4f '
                         'replace: %.1f%% A/B anchors: %.1f/%.1f negatives: %.1f',
                         epoch_num, display_epochs, *means[:4], means[4] * 100, *means[5:])


def main(argv=None):
    args = get_args(argv)
    if args.batch_size < 2:
        raise ValueError('batch_size must be at least 2 for cross-case fusion.')
    if args.max_iterations < 1 or args.save_interval < 1 or args.temperature <= 0:
        raise ValueError('max_iterations, save_interval and temperature must be positive.')

    cudnn.deterministic = True
    cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = os.path.join(args.root_path, args.data_dir)
    train_set = Pretrain_Datasets(data_dir, args.cluster_path)
    args.sam_seg_class = train_set.num_classes
    case_count = len({name.rsplit('_slice', 1)[0] for name in train_set.sample_list})
    if case_count < 2:
        raise ValueError('Cross-case fusion needs slices from at least two cases.')
    print(f'Cluster training manifest: {case_count} cases, {len(train_set)} slices, '
          f'{args.sam_seg_class} classes', flush=True)

    snapshot_path = os.path.join(args.model_root, args.datasets, args.exp_name)
    if os.path.exists(snapshot_path):
        raise FileExistsError(f'Experiment directory already exists: {snapshot_path}; change exp_name.')
    os.makedirs(snapshot_path)
    with open(os.path.join(snapshot_path, 'pretrain_config.json'), 'w') as file:
        json.dump(vars(args), file, ensure_ascii=False, indent=2)
    logging.basicConfig(
        level=logging.INFO, format='[%(asctime)s] %(message)s',
        handlers=[logging.FileHandler(os.path.join(snapshot_path, 'log.txt')),
                  logging.StreamHandler(sys.stdout)])
    logging.info('Cluster training manifest: %d cases, %d slices from %s',
                 case_count, len(train_set), data_dir)
    logging.info('Starting pseudo-semantic dual-source pretraining: %s', vars(args))
    train(args, snapshot_path, train_set)


if __name__ == '__main__':
    main()
