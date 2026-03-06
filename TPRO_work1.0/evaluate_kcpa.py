from datetime import datetime
import argparse
import glob
import logging
import os
import re
import time

import albumentations as A
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
import ttach as tta
from albumentations.pytorch import ToTensorV2
from PIL import Image
from skimage import morphology
from skimage.segmentation import slic
from tqdm import tqdm

from cls_network.model_kcpa import ClsNetwork
from utils.evaluate import ConfusionMatrixAllClass
from utils.pyutils import set_seed, setup_logger
from utils.trainutils import get_mean_std


start_time = datetime.now()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dataset", type=str, default="luad")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--palette_path", type=str, default="./datasets/luad_palette.npy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backbone", type=str, default="mit_b1")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--label_feature_path", type=str, default=None)
    parser.add_argument("--knowledge_feature_path", type=str, default=None)
    parser.add_argument("--n_ratio", type=float, default=0.5)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--cls_gate", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--slic_segments", type=int, default=256)
    parser.add_argument("--slic_compactness", type=float, default=10.0)
    return parser.parse_args()


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def resolve_model_dir(model_path):
    if "/checkpoints/" in model_path:
        return model_path.split("/checkpoints/")[0]
    if "\\checkpoints\\" in model_path:
        return model_path.split("\\checkpoints\\")[0]
    return os.path.dirname(os.path.dirname(model_path))


def parse_train_cls_label(img_path, dataset, cls_num_classes):
    if dataset == "luad":
        term_split = re.split(r"-\[|\]\.", img_path)
        if len(term_split) > 1:
            return np.array(list(map(int, term_split[1].split(" "))), dtype=np.float32).reshape(1, -1)
    elif dataset == "bcss":
        term_split = re.split(r"\[|\]", img_path)
        if len(term_split) > 1:
            return np.array([int(x) for x in term_split[1]], dtype=np.float32).reshape(1, -1)
    return np.zeros((1, cls_num_classes), dtype=np.float32)


def get_refined_cam_with_bg(cam, spatial_affinity, inputs, gate_label, alpha=10.0, n_segments=256, compactness=10):
    with torch.no_grad():
        b, nc, hc, wc = cam.shape
        gate_label = gate_label.float().view(b, nc, 1, 1)

        # 1. ReLU & normalize logits to [0, 1]
        cam = torch.relu(cam)
        c_max = torch.amax(cam, dim=(2, 3), keepdim=True)
        c_min = torch.amin(cam, dim=(2, 3), keepdim=True)
        cam_norm = (cam - c_min) / (c_max - c_min + 1e-6)

        # 2. category gate
        cam_norm = cam_norm * gate_label

        # 3. SABR propagation in normalized probability space
        hw = hc * wc
        refined_list = []

        for i in range(b):
            try:
                image_np = inputs[i].detach().permute(1, 2, 0).cpu().numpy().astype(np.float64)
                try:
                    slic_labels = slic(
                        image_np,
                        n_segments=n_segments,
                        compactness=compactness,
                        start_label=1,
                        channel_axis=-1,
                    )
                except TypeError:
                    slic_labels = slic(
                        image_np,
                        n_segments=n_segments,
                        compactness=compactness,
                        start_label=1,
                    )

                slic_tensor = torch.from_numpy(slic_labels).float().unsqueeze(0).unsqueeze(0).to(cam.device)
                slic_down = F.interpolate(slic_tensor, size=(hc, wc), mode="nearest").squeeze(0).squeeze(0).long()
                slic_1d = slic_down.reshape(hw)
                mask = (slic_1d.unsqueeze(1) == slic_1d.unsqueeze(0)).float()

                affinity = spatial_affinity[i]
                refined_affinity = affinity * mask
                refined_affinity = refined_affinity / (refined_affinity.sum(dim=1, keepdim=True) + 1e-6)

                cam_flat = cam_norm[i].reshape(nc, hw)
                refined_cam_flat = torch.matmul(cam_flat, refined_affinity.t())
                refined_cam = refined_cam_flat.reshape(nc, hc, wc)
            except Exception:
                refined_cam = cam_norm[i]

            refined_list.append(refined_cam)

        refined_cam_batch = torch.stack(refined_list, dim=0)

        # 4. upsample to input resolution
        _, _, h_in, w_in = inputs.shape
        refined_cam_up = F.interpolate(refined_cam_batch, size=(h_in, w_in), mode="bilinear", align_corners=False)

        # 5. build background and concat
        cam_max_val = torch.max(refined_cam_up, dim=1, keepdim=True)[0]
        bg_cam = (1.0 - cam_max_val).clamp(min=0.0) ** alpha
        cam_all = torch.cat([refined_cam_up, bg_cam], dim=1)

        return cam_all


def main():
    args = get_args()
    set_seed(args.seed)
    palette = list(np.load(args.palette_path))

    args.dataset = args.dataset.lower()
    if args.dataset == "luad":
        args.seg_num_classes = 5
        args.cls_num_classes = 4
        if args.cls_gate is None:
            args.cls_gate = 0.15
        args.img_root = "./data/LUAD-HistoSeg/{}/img/*.png".format(args.split)
        args.mask_root = "./data/LUAD-HistoSeg/{}/mask/*.png".format(args.split)
    elif args.dataset == "bcss":
        args.seg_num_classes = 5
        args.cls_num_classes = 4
        if args.cls_gate is None:
            args.cls_gate = 0.4
        args.img_root = "./data/BCSS-WSSS/{}/img/*.png".format(args.split)
        args.mask_root = "./data/BCSS-WSSS/{}/mask/*.png".format(args.split)
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))

    img_paths = sorted(glob.glob(args.img_root))
    mask_candidates = sorted(glob.glob(args.mask_root))
    mask_map = {os.path.basename(p): p for p in mask_candidates}
    mask_paths = [mask_map.get(os.path.basename(p), None) for p in img_paths]

    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)

    model_dir = resolve_model_dir(args.model_path)
    test_dir = os.path.join(model_dir, "test_log")
    os.makedirs(test_dir, exist_ok=True)
    setup_logger(os.path.join(test_dir, "eval-kcpa-{}.log".format(args.split)))
    logging.info(args)

    device = torch.device("cuda:{}".format(args.gpu) if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(args.gpu)
    logging.info("using {} device.".format(device))

    model = ClsNetwork(
        backbone=args.backbone,
        stride=[4, 2, 2, 1],
        cls_num_classes=args.cls_num_classes,
        pretrained=True,
        n_ratio=args.n_ratio,
        l_fea_path=args.label_feature_path,
        k_fea_path=args.knowledge_feature_path,
    )

    ckpt = torch.load(args.model_path, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state_dict = {k: v for k, v in state_dict.items() if k in model.state_dict().keys()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    logging.info("loading from checkpoint: {}".format(os.path.basename(args.model_path)))

    mean, std = get_mean_std(args.dataset)
    transform = A.Compose(
        [
            A.Normalize(mean, std),
            ToTensorV2(transpose_mask=True),
        ]
    )

    tta_transform = tta.Compose(
        [
            tta.HorizontalFlip(),
            tta.Multiply(factors=[0.9, 1.0, 1.1]),
        ]
    )

    has_gt = any([p is not None for p in mask_paths])
    seg_matrix = ConfusionMatrixAllClass(num_classes=args.seg_num_classes) if has_gt else None
    all_cls_pred = []
    all_cls_label = []

    with torch.no_grad():
        for idx, img_path in tqdm(enumerate(img_paths), total=len(img_paths), ncols=100, ascii=" >="):
            mask_path = mask_paths[idx]
            img_name = os.path.splitext(os.path.basename(img_path))[0]

            img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
            if img is None:
                continue

            if mask_path is not None and os.path.exists(mask_path):
                raw_mask = np.array(Image.open(mask_path)).astype(np.uint8)
            else:
                raw_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

            transformed = transform(image=img, mask=raw_mask[:, :, None])
            inputs = transformed["image"].float().unsqueeze(0).to(device)
            gt_mask = transformed["mask"].float().unsqueeze(0).long().to(device)

            if args.split == "train":
                cls_label_np = parse_train_cls_label(img_path, args.dataset, args.cls_num_classes)
            else:
                cls_label_np = np.zeros((1, args.cls_num_classes), dtype=np.float32)
                if mask_path is not None and os.path.exists(mask_path):
                    uniq = np.unique(raw_mask)
                    uniq = uniq if uniq[-1] != (args.seg_num_classes - 1) else uniq[:-1]
                    cls_label_np[:, uniq] = 1.0

            cls_logits_base, _, _, _, _, _ = model(inputs)
            cls_pred_np = (torch.sigmoid(cls_logits_base) > 0.5).float().cpu().numpy()
            all_cls_pred.append(cls_pred_np)
            all_cls_label.append(cls_label_np)

            cam_all_tta = []
            for tta_trans in tta_transform:
                aug_inputs = tta_trans.augment_image(inputs)
                cls_logits, cam, _, _, spatial_affinity, _ = model(aug_inputs)

                if args.split == "train":
                    label_for_cam = torch.from_numpy(cls_label_np).to(device).float()
                else:
                    label_for_cam = (torch.sigmoid(cls_logits) > args.cls_gate).float()

                cam_with_bg = get_refined_cam_with_bg(
                    cam=cam,
                    spatial_affinity=spatial_affinity,
                    inputs=aug_inputs,
                    gate_label=label_for_cam,
                    alpha=args.alpha,
                    n_segments=args.slic_segments,
                    compactness=args.slic_compactness,
                )
                cam_with_bg = tta_trans.deaugment_mask(cam_with_bg)
                cam_all_tta.append(cam_with_bg.unsqueeze(0))

            cam_all = torch.cat(cam_all_tta, dim=0).mean(dim=0)

            if args.dataset == "luad":
                gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                _, binary = cv.threshold(gray, 200, 255, cv.THRESH_BINARY)
                binary = np.uint8(binary)
                dst = morphology.remove_small_objects(binary == 255, min_size=80, connectivity=1).astype(np.uint8)
                priori_bg_mask = (1 - dst).reshape(1, 1, img.shape[0], img.shape[1])
                priori_bg_mask = torch.from_numpy(priori_bg_mask).to(device)
                cam_all[:, :-1, :, :] *= priori_bg_mask

            output = torch.argmax(cam_all, dim=1, keepdim=True).long()

            if args.save_dir is not None:
                pred_mask = Image.fromarray(output.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)).convert("P")
                pred_mask.putpalette(palette)
                pred_mask.save(os.path.join(args.save_dir, img_name + ".png"))

            if seg_matrix is not None and mask_path is not None and os.path.exists(mask_path):
                seg_matrix.update(gt_mask.clone(), output.clone())

    all_cls_pred = np.concatenate(all_cls_pred, axis=0) if len(all_cls_pred) > 0 else np.zeros((0, args.cls_num_classes))
    all_cls_label = np.concatenate(all_cls_label, axis=0) if len(all_cls_label) > 0 else np.zeros((0, args.cls_num_classes))

    if all_cls_pred.shape[0] > 0:
        acc = (all_cls_pred == all_cls_label).all(axis=1).sum() / all_cls_pred.shape[0] * 100.0
        per_cls_acc = (all_cls_pred == all_cls_label).sum(axis=0) / all_cls_pred.shape[0] * 100.0
        logging.info("acc: {:.2f}".format(acc))
        if len(per_cls_acc) >= 4:
            logging.info(
                "per_cls_acc: {:.2f}, {:.2f}, {:.2f}, {:.2f}, mean: {:.2f}".format(
                    per_cls_acc[0], per_cls_acc[1], per_cls_acc[2], per_cls_acc[3], per_cls_acc.mean()
                )
            )

    if seg_matrix is not None:
        iou = seg_matrix.compute()[2] * 100.0
        logging.info("IoU: {}, mIoU: {:.4f}".format(list(iou.cpu().numpy()), iou.cpu().numpy()[:-1].mean()))

    end_time = datetime.now()
    logging.info("inference finished, cost time: {} min".format((end_time - start_time).seconds // 60))


if __name__ == "__main__":
    main()
