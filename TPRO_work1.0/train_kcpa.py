import argparse
import datetime
import logging
import os
import random

import cv2 as cv
import numpy as np
import ttach as tta
import wandb
from omegaconf import OmegaConf
from skimage import morphology
from skimage.segmentation import slic
from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from cls_network.model_kcpa import ClsNetwork
from utils.evaluate import ConfusionMatrixAllClass
from utils.loss_kcpa import PrototypeContrastiveLoss
from utils.optimizer import PolyWarmupAdamW
from utils.pyutils import AverageMeter, set_seed, setup_logger, str2bool
from utils.trainutils import all_reduced, get_cls_dataset


start_time = datetime.datetime.now()

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default=None)
parser.add_argument("--local_rank", "--local-rank", dest="local_rank", default=-1, type=int, help="local_rank")
parser.add_argument("--backend", default="nccl")
parser.add_argument("--wandb_log", type=str2bool, default=False)
args = parser.parse_args()
if args.local_rank < 0:
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_seg_label(cams, inputs, label):
    with torch.no_grad():
        b, _, h, w = inputs.shape
        label = label.float().view(b, -1, 1, 1)

        cams = torch.relu(cams)
        channel_max = torch.amax(cams, dim=(2, 3), keepdim=True)
        channel_min = torch.amin(cams, dim=(2, 3), keepdim=True)
        cams = (cams - channel_min) / (channel_max - channel_min + 1e-6)
        cams = cams * label
        cams = F.interpolate(cams, size=(h, w), mode="bilinear", align_corners=False)

        cam_max = torch.max(cams, dim=1, keepdim=True)[0]
        bg_cam = (1.0 - cam_max) ** 10
        cam_all = torch.cat([cams, bg_cam], dim=1)

    return cam_all


def apply_sabr(cam, spatial_affinity, inputs):
    with torch.no_grad():
        b, nc, hc, wc = cam.shape
        hw = hc * wc
        refined_list = []

        for i in range(b):
            try:
                image_np = inputs[i].detach().permute(1, 2, 0).cpu().numpy().astype(np.float64)
                try:
                    slic_labels = slic(
                        image_np,
                        n_segments=256,
                        compactness=10,
                        start_label=1,
                        channel_axis=-1,
                    )
                except TypeError:
                    slic_labels = slic(
                        image_np,
                        n_segments=256,
                        compactness=10,
                        start_label=1,
                    )

                slic_tensor = torch.from_numpy(slic_labels).float().unsqueeze(0).unsqueeze(0).to(cam.device)
                slic_down = F.interpolate(slic_tensor, size=(hc, wc), mode="nearest").squeeze(0).squeeze(0).long()
                slic_1d = slic_down.reshape(hw)
                mask = (slic_1d.unsqueeze(1) == slic_1d.unsqueeze(0)).float()

                affinity = spatial_affinity[i]
                refined_affinity = affinity * mask
                refined_affinity = refined_affinity / (refined_affinity.sum(dim=1, keepdim=True) + 1e-6)

                cam_flat = cam[i].reshape(nc, hw)
                refined_cam_flat = torch.matmul(cam_flat, refined_affinity.t())
                refined_cam = refined_cam_flat.reshape(nc, hc, wc)
            except Exception:
                refined_cam = cam[i]

            refined_list.append(refined_cam)

        refined_cam = torch.stack(refined_list, dim=0)
    return refined_cam


def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now()
    time_now = time_now.replace(microsecond=0)
    scale = (total_iter - cur_iter) / float(cur_iter)
    delta = time_now - time0
    eta = delta * scale
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)


def validate(model=None, data_loader=None, cfg=None):
    model.eval()
    avg_meter = AverageMeter()
    seg_matrix = ConfusionMatrixAllClass(num_classes=cfg.dataset.cls_num_classes + 1)

    tta_transform = tta.Compose(
        [
            tta.HorizontalFlip(),
            tta.Multiply(factors=[0.9, 1.0, 1.1]),
        ]
    )
    cls_gate = 0.15 if cfg.dataset.name == "luad" else 0.4

    with torch.no_grad():
        for data in tqdm(data_loader, total=len(data_loader), ncols=100, ascii=" >="):
            name, inputs, cls_label, labels = data
            inputs = inputs.cuda().float()
            labels = labels.cuda().long()
            cls_label = cls_label.cuda().float()

            cls_logits, cam, _, _, spatial_affinity, _ = model(inputs)
            cls_pred = (torch.sigmoid(cls_logits) > 0.5).float()
            all_cls_acc = (cls_pred == cls_label).all(dim=1).float().sum() / cls_pred.shape[0] * 100
            avg_cls_acc = ((cls_pred == cls_label).sum(dim=0) / cls_pred.shape[0]).mean() * 100
            avg_meter.add({"all_cls_acc": all_cls_acc, "avg_cls_acc": avg_cls_acc})

            cams = []
            for tta_trans in tta_transform:
                augmented_tensor = tta_trans.augment_image(inputs)
                cls_logits_tta, cam_tta, _, _, affinity_tta, _ = model(augmented_tensor)
                cam_tta = apply_sabr(cam_tta, affinity_tta, augmented_tensor)
                gate_label = (torch.sigmoid(cls_logits_tta) > cls_gate).float()
                cam_tta = get_seg_label(cam_tta, augmented_tensor, gate_label)
                cam_tta = tta_trans.deaugment_mask(cam_tta).unsqueeze(dim=0)
                cams.append(cam_tta)

            cam_all = torch.cat(cams, dim=0).mean(dim=0)

            if cfg.dataset.name == "luad":
                img = cv.imread(os.path.join(cfg.dataset.val_root, "valid", "img", name[0]), cv.IMREAD_UNCHANGED)
                if img is not None:
                    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                    _, binary = cv.threshold(gray, 200, 255, cv.THRESH_BINARY)
                    binary = np.uint8(binary)
                    dst = morphology.remove_small_objects(binary == 255, min_size=80, connectivity=1).astype(np.uint8)
                    priori_bg_mask = (1 - dst).reshape(1, 1, img.shape[0], img.shape[1])
                    priori_bg_mask = torch.from_numpy(priori_bg_mask).to(cam_all.device)
                    cam_all[:, :-1, :, :] *= priori_bg_mask

            pred_label = torch.argmax(cam_all, dim=1)
            seg_matrix.update(labels.detach().clone(), pred_label.clone())

    all_cls_acc = avg_meter.pop("all_cls_acc")
    avg_cls_acc = avg_meter.pop("avg_cls_acc")
    seg_score = seg_matrix.compute()[2]
    model.train()
    return all_cls_acc, avg_cls_acc, seg_score


def train(cfg):
    num_workers = 10

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend=args.backend)
    n_gpus = dist.get_world_size()

    time0 = datetime.datetime.now().replace(microsecond=0)

    train_dataset, val_dataset = get_cls_dataset(cfg)
    logging.info("use {} images for training, {} images for validation".format(len(train_dataset), len(val_dataset)))
    logging.info("use {} gpus for distributed training".format(n_gpus))

    g = torch.Generator()
    g.manual_seed(0)
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.samples_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        shuffle=False,
        sampler=train_sampler,
        worker_init_fn=seed_worker,
        generator=g,
        prefetch_factor=4,
    )
    iters_per_epoch = len(train_loader)
    cfg.train.max_iters = cfg.train.epoch * iters_per_epoch
    cfg.train.eval_iters = iters_per_epoch
    cfg.scheduler.warmup_iter = cfg.scheduler.warmup_iter * iters_per_epoch

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    device = torch.device("cuda", args.local_rank)

    wetr = ClsNetwork(
        backbone=cfg.model.backbone.config,
        stride=cfg.model.backbone.stride,
        cls_num_classes=cfg.dataset.cls_num_classes,
        n_ratio=cfg.model.n_ratio,
        pretrained=cfg.train.pretrained,
        k_fea_path=cfg.model.knowledge_feature_path,
        l_fea_path=cfg.model.label_feature_path,
    )
    logging.info("\nNetwork config: \n%s" % (wetr))
    param_groups = wetr.get_param_groups()
    wetr.to(device)
    wetr.train()

    optimizer = PolyWarmupAdamW(
        params=param_groups,
        lr=cfg.optimizer.learning_rate,
        weight_decay=cfg.optimizer.weight_decay,
        betas=cfg.optimizer.betas,
        warmup_iter=cfg.scheduler.warmup_iter,
        max_iter=cfg.train.max_iters,
        warmup_ratio=cfg.scheduler.warmup_ratio,
        power=cfg.scheduler.power,
    )
    logging.info("\nOptimizer: \n%s" % optimizer)

    train_loader_iter = iter(train_loader)
    train_sampler.set_epoch(np.random.randint(cfg.train.max_iters))
    wetr = DistributedDataParallel(wetr, device_ids=[args.local_rank], find_unused_parameters=False)

    avg_meter = AverageMeter()
    bce_loss_func = nn.BCEWithLogitsLoss()
    proto_loss_func = PrototypeContrastiveLoss(tau=0.07)
    best_val_miou = 0.0

    for n_iter in range(cfg.train.max_iters):
        wetr.train()
        try:
            img_name, inputs, cls_labels, _ = next(train_loader_iter)
        except Exception:
            train_sampler.set_epoch(int((n_iter + 1) / iters_per_epoch))
            train_loader_iter = iter(train_loader)
            img_name, inputs, cls_labels, _ = next(train_loader_iter)

        inputs = inputs.to(device).float()
        cls_labels = cls_labels.to(device).float()

        cls_logits, cam, v_enhanced, p_t, spatial_affinity, knowledge_cam = wetr(inputs)

        assert cls_logits.shape == cls_labels.shape, (
            "Shape mismatch before BCE: cls_logits={}, cls_labels={}".format(
                tuple(cls_logits.shape), tuple(cls_labels.shape)
            )
        )
        loss_bce = bce_loss_func(cls_logits, cls_labels)
        loss_proto = proto_loss_func(v_enhanced, p_t, cls_labels, knowledge_cam)
        loss = loss_bce + 0.5 * loss_proto

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        cls_pred = (torch.sigmoid(cls_logits) > 0.5).float()
        all_cls_acc = (cls_pred == cls_labels).all(dim=1).float().sum() / cls_labels.shape[0] * 100
        avg_cls_acc = ((cls_pred == cls_labels).sum(dim=0) / cls_labels.shape[0]).mean() * 100

        all_reduced(loss, n_gpus)
        all_reduced(loss_bce, n_gpus)
        all_reduced(loss_proto, n_gpus)
        all_reduced(all_cls_acc, n_gpus)
        all_reduced(avg_cls_acc, n_gpus)

        avg_meter.add(
            {
                "loss": loss,
                "loss_bce": loss_bce,
                "loss_proto": loss_proto,
                "all_cls_acc": all_cls_acc,
                "avg_cls_acc": avg_cls_acc,
            }
        )

        if args.local_rank == 0:
            if (n_iter + 1) % 100 == 0:
                delta, eta = cal_eta(time0, n_iter + 1, cfg.train.max_iters)
                cur_lr = optimizer.param_groups[0]["lr"]
                logging.info(
                    "Iter: %d / %d; Elasped: %s; ETA: %s; LR: %.3e; loss: %.4f; "
                    "loss_bce: %.4f; loss_proto: %.4f; all_acc: %.2f; avg_acc: %.2f"
                    % (
                        n_iter + 1,
                        cfg.train.max_iters,
                        delta,
                        eta,
                        cur_lr,
                        loss,
                        loss_bce,
                        loss_proto,
                        all_cls_acc,
                        avg_cls_acc,
                    )
                )

            if args.wandb_log:
                iter_wandb_log = {"iter_log/lr{}".format(i): x["lr"] for i, x in enumerate(optimizer.param_groups)}
                iter_wandb_log.update(
                    {
                        "iter_log/iter_train_loss": loss.item(),
                        "iter_log/iter_train_loss_bce": loss_bce.item(),
                        "iter_log/iter_train_loss_proto": loss_proto.item(),
                    }
                )
                wandb.log(iter_wandb_log, step=n_iter)

            if (n_iter + 1) % cfg.train.eval_iters == 0 or (n_iter + 1) == cfg.train.max_iters:
                train_loss = avg_meter.pop("loss")
                train_loss_bce = avg_meter.pop("loss_bce")
                train_loss_proto = avg_meter.pop("loss_proto")
                train_all_cls_acc = avg_meter.pop("all_cls_acc")
                train_avg_cls_acc = avg_meter.pop("avg_cls_acc")

                val_all_acc, val_avg_acc, val_iou = validate(model=wetr, data_loader=val_loader, cfg=cfg)

                logging.info("val all acc: %.6f" % val_all_acc)
                logging.info("val avg acc: %.6f" % val_avg_acc)
                logging.info("val score: {}, mIoU: {:.4f}".format(val_iou, val_iou[:-1].mean()))

                wandb_log = {
                    "loss/train_loss": train_loss,
                    "loss/train_loss_bce": train_loss_bce,
                    "loss/train_loss_proto": train_loss_proto,
                    "acc/train_all_cls_acc": train_all_cls_acc,
                    "acc/train_avg_cls_acc": train_avg_cls_acc,
                    "acc/val_all_cls_acc": val_all_acc,
                    "acc/val_avg_cls_acc": val_avg_acc,
                    "miou/val_mIOU": val_iou[:-1].mean(),
                }
                if args.wandb_log:
                    wandb.log(wandb_log, step=n_iter)

                state_dict = {
                    "cfg": cfg,
                    "iter": n_iter,
                    "optimizer": optimizer.state_dict(),
                    "model": wetr.module.state_dict(),
                }
                if val_iou[:-1].mean() > best_val_miou:
                    best_val_miou = val_iou[:-1].mean()
                    torch.save(state_dict, os.path.join(cfg.work_dir.ckpt_dir, "best_kcpa_cam.pth"))

    dist.barrier()
    end_time = datetime.datetime.now()
    logging.info("cost {}".format(end_time - start_time))


if __name__ == "__main__":
    cfg = OmegaConf.load(args.config)
    cfg.work_dir.dir = os.path.dirname(args.config)

    timestamp = "{0:%Y-%m-%d-%H-%M}".format(datetime.datetime.now())
    cfg.work_dir.ckpt_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.ckpt_dir, timestamp)
    cfg.work_dir.pred_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.pred_dir)
    cfg.work_dir.train_log_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.train_log_dir)

    os.makedirs(cfg.work_dir.dir, exist_ok=True)
    os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.train_log_dir, exist_ok=True)

    if args.local_rank == 0:
        if args.wandb_log:
            wandb.init(project=f"KCPA-{cfg.dataset.name}-cls")
        setup_logger(filename=os.path.join(cfg.work_dir.train_log_dir, timestamp + ".log"))
        logging.info("\nargs: %s" % args)
        logging.info("\nconfigs: %s" % cfg)

    set_seed(0)
    train(cfg=cfg)
