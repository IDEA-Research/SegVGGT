import logging
import os
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize
from hydra.utils import instantiate


def setup_evaluation_logger(output_dir, logger_name="eval_instance_seg", log_filename="evaluation.log"):
    """Create a file+console logger for evaluation scripts."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = osp.join(output_dir, log_filename)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def log_message(logger, msg, level="INFO"):
    """Log a message when a logger is available, otherwise print."""
    if logger is None:
        print(msg)
        return

    level = level.upper()
    if level == "ERROR":
        logger.error(msg)
    elif level == "WARNING":
        logger.warning(msg)
    elif level == "DEBUG":
        logger.debug(msg)
    else:
        logger.info(msg)


def load_model_for_eval(config_name, ckpt_path, device, dtype, config_dir=osp.join("..", "configs", "eval")):
    """Instantiate a model from Hydra config and load checkpoint weights."""
    with initialize(version_base=None, config_path=config_dir):
        cfg = compose(config_name=config_name)

    model = instantiate(cfg.model, _recursive_=False)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    model = model.to(device)
    model = model.to(dtype)
    model.eval()
    return model, cfg, missing, unexpected


def load_camera_intrinsic(scene_path, log_fn):
    """Load a 3x3 depth intrinsic matrix from a ScanNet-style scene directory."""
    intrinsic_path = osp.join(scene_path, "intrinsic", "intrinsic_depth.txt")
    if osp.exists(intrinsic_path):
        try:
            intrinsic_4x4 = np.loadtxt(intrinsic_path)
            if not np.isfinite(intrinsic_4x4).all():
                log_fn(f"Invalid intrinsic matrix values found in {intrinsic_path}", level="WARNING")
            if intrinsic_4x4.shape == (4, 4):
                return intrinsic_4x4[:3, :3]
            if intrinsic_4x4.shape == (3, 3):
                return intrinsic_4x4
            log_fn(f"Unexpected intrinsic matrix shape: {intrinsic_4x4.shape}", level="WARNING")
        except Exception as exc:
            log_fn(f"Error loading intrinsic from {intrinsic_path}: {exc}", level="ERROR")
    else:
        log_fn(f"No intrinsic file found at {intrinsic_path}", level="WARNING")
    return None


def load_camera_pose(pose_path, log_fn):
    """Load a 4x4 camera-to-world pose matrix."""
    try:
        pose_matrix = np.loadtxt(pose_path)
        if pose_matrix.shape != (4, 4):
            log_fn(f"Unexpected pose matrix shape: {pose_matrix.shape}", level="WARNING")
            return None
        if not np.isfinite(pose_matrix).all():
            log_fn(f"Invalid pose matrix (inf/nan) in {pose_path}", level="WARNING")
            return None
        return pose_matrix
    except Exception as exc:
        log_fn(f"Error loading pose from {pose_path}: {exc}", level="ERROR")
        return None


def predict_by_feat_instance(
    cls_preds,
    pred_masks,
    topk_insts=600,
    mask_thr=0.4,
    score_threshold=0.0,
    npoint_thr=200,
    obj_normalization=True,
    class_agnostic=False,
):
    """Decode instance query logits and masks without NMS."""
    cls_preds = cls_preds.cpu()
    pred_masks = pred_masks.cpu()

    if class_agnostic:
        probs = F.softmax(cls_preds, dim=-1)
        scores = 1.0 - probs[:, -1]

        num_queries = scores.shape[0]
        topk = min(topk_insts, num_queries)
        scores, topk_idx = scores.topk(topk, sorted=False)

        mask_pred = pred_masks[topk_idx]
        mask_pred_sigmoid = mask_pred.sigmoid()

        if obj_normalization:
            mask_scores = (mask_pred_sigmoid * (mask_pred > 0)).sum(1) / ((mask_pred > 0).sum(1) + 1e-6)
            scores = scores * mask_scores

        labels = torch.zeros_like(scores, dtype=torch.long)
    else:
        n_classes = cls_preds.shape[1] - 1
        scores = F.softmax(cls_preds, dim=-1)[:, :-1]

        labels = torch.arange(n_classes, device=scores.device).unsqueeze(0).repeat(len(cls_preds), 1).flatten(0, 1)
        scores, topk_idx = scores.flatten(0, 1).topk(topk_insts, sorted=False)
        labels = labels[topk_idx]

        topk_idx = torch.div(topk_idx, n_classes, rounding_mode="floor")
        mask_pred = pred_masks[topk_idx]
        mask_pred_sigmoid = mask_pred.sigmoid()

        if obj_normalization:
            mask_scores = (mask_pred_sigmoid * (mask_pred > 0)).sum(1) / ((mask_pred > 0).sum(1) + 1e-6)
            scores = scores * mask_scores
        else:
            scores = scores.float()

    mask_pred = mask_pred_sigmoid > mask_thr

    score_mask = scores > score_threshold
    scores = scores[score_mask]
    labels = labels[score_mask]
    mask_pred = mask_pred[score_mask]

    mask_pointnum = mask_pred.sum(1)
    npoint_mask = mask_pointnum > npoint_thr
    scores = scores[npoint_mask]
    labels = labels[npoint_mask]
    mask_pred = mask_pred[npoint_mask]

    return mask_pred, labels, scores


def infer_instance_predictions(model, images, dtype, mask_thr, class_agnostic=False):
    """Run the SegVGGT instance branch and decode 2D instance masks."""
    with torch.autocast(device_type=images.device.type, dtype=dtype):
        if model.aggregator.enable_instance_seg:
            aggregated_tokens_list, ps_idx, instance_queries, _ = model.aggregator(images)
        else:
            aggregated_tokens_list, ps_idx = model.aggregator(images)
            raise ValueError("Instance evaluation requires a checkpoint with enable_instance_seg=True.")

    _, _, feature_map = model.semantic_head(aggregated_tokens_list, images, ps_idx)
    instance_queries_for_mask = model.aggregator.instance_queries_proj(instance_queries)
    instance_map_logits = torch.einsum("bnd, bshwd -> bn shw", instance_queries_for_mask, feature_map).squeeze(0)
    instance_label_logits = model.semantic_head.scratch.output_instance(instance_queries_for_mask).squeeze(0)

    instance_query_num, seq_len, mask_h, mask_w = instance_map_logits.shape
    mask_pred, labels, scores = predict_by_feat_instance(
        instance_label_logits,
        instance_map_logits.view(instance_query_num, -1),
        mask_thr=mask_thr,
        class_agnostic=class_agnostic,
    )
    return mask_pred, labels, scores, seq_len, mask_h, mask_w
