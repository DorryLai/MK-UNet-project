#!/usr/bin/env python
"""Original MK-UNet training adapted for CPU, saves to original_result."""
import os, sys, time, logging
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import CosineAnnealingLR

from mkunet_network import MK_UNet
from utils.dataloader_polyp import get_loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter, cal_params_flops


def structure_loss(pred, mask, w=1):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (w * (wbce + wiou)).mean()

def dice_coefficient(predicted, labels):
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    total = predicted_flat.sum() + labels_flat.sum()
    return (2. * intersection + smooth) / (total + smooth)

def iou(predicted, labels):
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    union = predicted_flat.sum() + labels_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def test(model, path, dataset, opt, device):
    data_path = os.path.join(path, dataset)
    image_root = f'{data_path}/images/'
    gt_root = f'{data_path}/masks/'
    model.eval()

    test_loader = get_loader(
        image_root=image_root, gt_root=gt_root,
        batchsize=opt['test_batchsize'], trainsize=opt['img_size'],
        shuffle=False, split='test', color_image=opt['color_image']
    )

    DSC, IOU, total_images = 0.0, 0.0, 0
    with torch.no_grad():
        for pack in test_loader:
            images, gts, original_shapes, _ = pack
            images = images.to(device)
            gts = gts.to(device).float()

            ress = model(images)
            predictions = ress[0] if isinstance(ress, list) else ress

            for i in range(len(images)):
                h_orig, w_orig = int(original_shapes[0][i]), int(original_shapes[1][i])
                p = predictions[i].unsqueeze(0)
                pred_resized = F.interpolate(p, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
                pred_resized = pred_resized.sigmoid().squeeze()
                pred_resized = (pred_resized - pred_resized.min()) / (pred_resized.max() - pred_resized.min() + 1e-8)

                g = gts[i].unsqueeze(0)
                gt_resized = F.interpolate(g, size=(h_orig, w_orig), mode='nearest').squeeze()

                input_binary = (pred_resized >= 0.5).float()
                target_binary = (gt_resized >= 0.2).float()
                total_images += 1

                DSC += dice_coefficient(input_binary, target_binary).item()
                IOU += iou(input_binary, target_binary).item()

    return DSC / total_images, IOU / total_images, total_images


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset_name = 'ClinicDB'
    chosen_net = 'MK_UNet'
    NET_CONFIGS = {
        'MK_UNet_T': [4, 8, 16, 24, 32],
        'MK_UNet_S': [8, 16, 32, 48, 80],
        'MK_UNet':   [16, 32, 64, 96, 160],
        'MK_UNet_M': [32, 64, 128, 192, 320],
        'MK_UNet_L': [64, 128, 256, 384, 512]
    }

    # CPU-friendly settings
    epochs = 20
    batchsize = 2
    test_batchsize = 2
    img_size = 352
    lr = 0.0005
    clip = 0.5

    train_path = './data/polyp/target/ClinicDB/train/'
    test_path = './data/polyp/target/ClinicDB/'

    dict_plot = {'val': [], 'test': []}
    best = 0.0
    test_dice_at_best_val = 0.0
    total_train_time = 0

    timestamp = time.strftime('%H%M%S')
    run_id = f"{dataset_name}_{chosen_net}_bs{batchsize}_lr{lr}_e{epochs}_cpu_t{timestamp}"
    train_save = f'./original_result/{run_id}/'
    os.makedirs(train_save, exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    logging.basicConfig(filename=f'logs/train_log_{run_id}.log', level=logging.INFO,
                        format='[%(asctime)s] %(message)s', force=True)

    print(f"Training: {run_id}")
    logging.info(f"Training: {run_id}")

    channels = NET_CONFIGS[chosen_net]
    model = MK_UNet(num_classes=1, in_channels=3, channels=channels)
    model.to(device)

    print(f"Network: {chosen_net} | Channels: {channels}")
    cal_params_flops(model, img_size, logging)

    optimizer = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    train_loader = get_loader(
        image_root=f'{train_path}/images/', gt_root=f'{train_path}/masks/',
        batchsize=batchsize, trainsize=img_size,
        shuffle=True, augmentation=True, split='train', color_image=True
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        loss_record = AvgMeter()
        size_rates = [0.75, 1, 1.25]
        total_step = len(train_loader)

        for i, (images, gts) in enumerate(train_loader, start=1):
            for rate in size_rates:
                optimizer.zero_grad()
                images = Variable(images).to(device)
                gts = Variable(gts).float().to(device)

                if rate != 1:
                    trainsize = int(round(img_size * rate / 32) * 32)
                    images = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                    gts = F.interpolate(gts, size=(trainsize, trainsize), mode='nearest')

                out = model(images)
                loss = structure_loss(out[0] if isinstance(out, list) else out, gts)

                loss.backward()
                clip_gradient(optimizer, clip)
                optimizer.step()

                if rate == 1:
                    loss_record.update(loss.data, batchsize)

            if i % 10 == 0 or i == total_step:
                print(f'{datetime.now()} Epoch [{epoch:03d}/{epochs:03d}], Step [{i:04d}/{total_step:04d}], '
                      f'LR: {optimizer.param_groups[0]["lr"]:.6f}, Loss: {loss_record.show():.4f}')

        total_train_time += (time.time() - epoch_start)
        scheduler.step()

        # Save last
        torch.save(model.state_dict(), os.path.join(train_save, f"{run_id}-last.pth"))

        # Validation & Test
        for ds in ['test', 'val']:
            d_dice, d_iou, _ = test(model, test_path, ds, {'test_batchsize': test_batchsize, 'img_size': img_size, 'color_image': True}, device)
            print(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
            logging.info(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
            dict_plot[ds].append(d_dice)

        # Best val
        if dict_plot['val'][-1] > best:
            best = dict_plot['val'][-1]
            test_dice_at_best_val = dict_plot['test'][-1]
            print(f"### Best Model Saved (Dice improved to {best:.4f}) ###")
            logging.info(f"### Best Model Saved (Dice improved to {best:.4f}) ###")
            torch.save(model.state_dict(), os.path.join(train_save, f"{run_id}-best.pth"))

    # FINAL SUMMARY
    summary = (f"\n{'='*40}\nFINAL RESULTS: {run_id}\n"
               f"Best Val Dice: {best:.4f}\n"
               f"Test Dice at Best Val: {test_dice_at_best_val:.4f}\n"
               f"Total Train Time: {total_train_time:.2f}s\n{'='*40}")
    print(summary)
    logging.info(summary)

    # Write metrics
    metrics_path = os.path.join(train_save, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(summary + '\n')
        f.write(f'Val Dice per epoch: {dict_plot["val"]}\n')
        f.write(f'Test Dice per epoch: {dict_plot["test"]}\n')

    # Also copy best model to root of original_result for convenience
    import shutil
    best_src = os.path.join(train_save, f"{run_id}-best.pth")
    best_dst = os.path.join('original_result', 'best_model.pth')
    shutil.copy(best_src, best_dst)
    print(f"Best model copied to {best_dst}")


if __name__ == '__main__':
    main()