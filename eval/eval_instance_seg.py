#
# SegVGGT
# url: https://github.com/IDEA-Research/SegVGGT
# Copyright (c) 2026 IDEA. All Rights Reserved.
#
import argparse
import os
import os.path as osp
import random

import cv2
import numpy as np
import torch

from eval.instance_eval_common import (
    infer_instance_predictions,
    load_camera_intrinsic,
    load_camera_pose,
    load_model_for_eval,
    log_message as emit_log_message,
    setup_evaluation_logger as build_evaluation_logger,
)
from eval.instance_seg_eval import instance_seg_eval
from eval.scannet_utils import adjust_class_ids, get_seg_label_mapping
from segvggt.utils.image import read_image_cv2


SCANNET20_VALID_CLASS_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39,
]
SCANNET20_CLASSES = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
    "picture", "counter", "desk", "curtain", "refrigerator", "showercurtrain", "toilet", "sink",
    "bathtub", "otherfurniture", "unlabeled",
]
SCANNET200_VALID_CLASS_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23,
    24, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 44, 45, 46,
    47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 82, 84, 86, 87, 88, 89, 90,
    93, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 110, 112,
    115, 116, 118, 120, 121, 122, 125, 128, 130, 131, 132, 134, 136, 138, 139,
    140, 141, 145, 148, 154, 155, 156, 157, 159, 161, 163, 165, 166, 168, 169,
    170, 177, 180, 185, 188, 191, 193, 195, 202, 208, 213, 214, 221, 229, 230,
    232, 233, 242, 250, 261, 264, 276, 283, 286, 300, 304, 312, 323, 325, 331,
    342, 356, 370, 392, 395, 399, 408, 417, 488, 540, 562, 570, 572, 581, 609,
    748, 776, 1156, 1163, 1164, 1165, 1166, 1167, 1168, 1169, 1170, 1171, 1172,
    1173, 1174, 1175, 1176, 1178, 1179, 1180, 1181, 1182, 1183, 1184, 1185,
    1186, 1187, 1188, 1189, 1190, 1191,
]
SCANNET200_CLASSES = [
    "wall", "floor", "chair", "table", "door", "couch", "cabinet", "shelf", "desk", "office chair", "bed",
    "pillow", "sink", "picture", "window", "toilet", "bookshelf", "monitor", "curtain", "book", "armchair",
    "coffee table", "box", "refrigerator", "lamp", "kitchen cabinet", "towel", "clothes", "tv", "nightstand",
    "counter", "dresser", "stool", "cushion", "plant", "ceiling", "bathtub", "end table", "dining table",
    "keyboard", "bag", "backpack", "toilet paper", "printer", "tv stand", "whiteboard", "blanket",
    "shower curtain", "trash can", "closet", "stairs", "microwave", "stove", "shoe", "computer tower",
    "bottle", "bin", "ottoman", "bench", "board", "washing machine", "mirror", "copier", "basket",
    "sofa chair", "file cabinet", "fan", "laptop", "shower", "paper", "person", "paper towel dispenser",
    "oven", "blinds", "rack", "plate", "blackboard", "piano", "suitcase", "rail", "radiator",
    "recycling bin", "container", "wardrobe", "soap dispenser", "telephone", "bucket", "clock", "stand",
    "light", "laundry basket", "pipe", "clothes dryer", "guitar", "toilet paper holder", "seat", "speaker",
    "column", "bicycle", "ladder", "bathroom stall", "shower wall", "cup", "jacket", "storage bin",
    "coffee maker", "dishwasher", "paper towel roll", "machine", "mat", "windowsill", "bar", "toaster",
    "bulletin board", "ironing board", "fireplace", "soap dish", "kitchen counter", "doorframe",
    "toilet paper dispenser", "mini fridge", "fire extinguisher", "ball", "hat", "shower curtain rod",
    "water cooler", "paper cutter", "tray", "shower door", "pillar", "ledge", "toaster oven", "mouse",
    "toilet seat cover dispenser", "furniture", "cart", "storage container", "scale", "tissue box",
    "light switch", "crate", "power outlet", "decoration", "sign", "projector", "closet door",
    "vacuum cleaner", "candle", "plunger", "stuffed animal", "headphones", "dish rack", "broom",
    "guitar case", "range hood", "dustpan", "hair dryer", "water bottle", "handicap bar", "purse", "vent",
    "shower floor", "water pitcher", "mailbox", "bowl", "paper bag", "alarm clock", "music stand",
    "projector screen", "divider", "laundry detergent", "bathroom counter", "object", "bathroom vanity",
    "closet wall", "laundry hamper", "bathroom stall door", "ceiling light", "trash bin", "dumbbell",
    "stair rail", "tube", "bathroom cabinet", "cd case", "closet rod", "coffee kettle", "structure",
    "shower head", "keyboard piano", "case of water bottles", "coat rack", "storage organizer",
    "folded chair", "fire alarm", "power strip", "calendar", "poster", "potted plant", "luggage",
    "mattress", "unlabeled",
]


def _map_scannet_semantic_labels(semantic_masks):
    return get_seg_label_mapping()[semantic_masks]


DATASET_SPECS = {
    "scannet": {
        "dataset_root": "data_processing/scannet",
        "bg_class_id": 20,
        "stuff_class_ids": [0, 1],
        "valid_class_ids": SCANNET20_VALID_CLASS_IDS,
        "classes": SCANNET20_CLASSES,
        "semantic_mapper": _map_scannet_semantic_labels,
    },
    "scannet200": {
        "dataset_root": "data_processing/scannet200",
        "bg_class_id": 200,
        "stuff_class_ids": [0, 1],
        "valid_class_ids": SCANNET200_VALID_CLASS_IDS,
        "classes": SCANNET200_CLASSES,
        "semantic_mapper": adjust_class_ids,
    },
}


eval_logger = None


def setup_evaluation_logger(output_dir, log_filename="evaluation.log"):
    global eval_logger
    eval_logger = build_evaluation_logger(output_dir, logger_name="eval_instance_seg", log_filename=log_filename)
    return eval_logger


def log_message(msg, level="INFO"):
    global eval_logger
    emit_log_message(eval_logger, msg, level)


def load_single_scene_data(dataset_root, scene_name, dataset_name, downsample_factor=20, target_width=518):
    dataset_spec = DATASET_SPECS[dataset_name]
    bg_class_id = dataset_spec["bg_class_id"]
    invalid_semantic_ids = dataset_spec["stuff_class_ids"] + [bg_class_id]

    point_cloud_path = osp.join(dataset_root, "points", f"{scene_name}.bin")
    points = np.fromfile(point_cloud_path, dtype=np.float32).reshape(-1, 6)

    semantic_3d_path = osp.join(dataset_root, "semantic_mask", f"{scene_name}.bin")
    semantic_3d_raw = np.fromfile(semantic_3d_path, dtype=np.int64)
    semantic_3d = dataset_spec["semantic_mapper"](semantic_3d_raw)

    instance_3d_path = osp.join(dataset_root, "instance_mask", f"{scene_name}.bin")
    instance_3d = np.fromfile(instance_3d_path, dtype=np.int64)
    instance_3d[np.isin(semantic_3d, invalid_semantic_ids)] = -1

    instance_ids = np.unique(instance_3d)
    if -1 in instance_ids:
        instance_ids = instance_ids[instance_ids >= 0]
    if len(instance_ids) == 0:
        raise ValueError(f"No valid instances found in scene {scene_name}")

    instance_mask_3d = []
    instance_labels = np.zeros((instance_ids.shape[0],), dtype=np.int64)
    for instance_idx, instance_id in enumerate(instance_ids):
        mask = instance_3d == instance_id
        instance_mask_3d.append(mask)
        semantic_labels = np.unique(semantic_3d[mask])
        if len(semantic_labels) == 1:
            instance_labels[instance_idx] = semantic_labels[0]
        else:
            instance_labels[instance_idx] = np.bincount(semantic_3d[mask]).argmax()
    instance_mask_3d = np.stack(instance_mask_3d, axis=0).astype(bool)

    super_points_path = osp.join(dataset_root, "super_points", f"{scene_name}.bin")
    super_points = np.fromfile(super_points_path, dtype=np.int64)

    scene_path = osp.join(dataset_root, "scenes_2d", scene_name)
    intrinsic_matrix = load_camera_intrinsic(scene_path, log_message)
    if intrinsic_matrix is None:
        log_message(f"Missing intrinsic matrix for scene {scene_name}.", level="ERROR")
        return None

    num_frames = len(os.listdir(osp.join(scene_path, "color")))
    valid_frames = []
    images = []
    intrinsics = []
    extrinsics = []
    depth_maps = []
    for frame_id in range(0, num_frames, downsample_factor):
        color_path = osp.join(scene_path, "color", f"{frame_id}.jpg")
        pose_path = osp.join(scene_path, "pose", f"{frame_id}.txt")
        depth_path = osp.join(scene_path, "depth", f"{frame_id}.png")

        if not all(osp.exists(path) for path in [color_path, depth_path, pose_path]):
            log_message(f"Missing data for frame {frame_id} in scene {scene_name}, skipping this frame.", level="WARNING")
            continue

        depth_map = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if depth_map is None:
            log_message(f"Failed to load depth map: {depth_path}", level="ERROR")
            continue
        depth_map = depth_map.astype(np.float32) / 1000.0

        height, width = depth_map.shape
        new_width = target_width
        new_height = round(height * (new_width / width) / 14) * 14
        depth_map = cv2.resize(depth_map, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        if new_height > new_width:
            start_y = (new_height - new_width) // 2
            depth_map = depth_map[start_y : start_y + new_width, :]

        image = read_image_cv2(color_path)
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
        if new_height > new_width:
            start_y = (new_height - new_width) // 2
            image = image[start_y : start_y + new_width, :, :]

        pose_matrix = load_camera_pose(pose_path, log_message)
        if pose_matrix is None:
            log_message(f"Invalid pose matrix for frame {frame_id} in scene {scene_name}, skipping this frame.", level="WARNING")
            continue

        try:
            extri_opencv = np.linalg.inv(pose_matrix)[:3]
        except np.linalg.LinAlgError:
            log_message(f"Singular pose matrix for frame {frame_id} in scene {scene_name}, skipping this frame.", level="WARNING")
            continue

        new_intrinsic_matrix = intrinsic_matrix.copy()
        new_intrinsic_matrix[0, 0] *= new_width / width
        new_intrinsic_matrix[1, 1] *= new_height / height
        new_intrinsic_matrix[0, 2] *= new_width / width
        new_intrinsic_matrix[1, 2] *= new_height / height
        if new_height > new_width:
            new_intrinsic_matrix[1, 2] -= (new_height - new_width) / 2

        valid_frames.append(frame_id)
        images.append(image)
        intrinsics.append(new_intrinsic_matrix)
        extrinsics.append(extri_opencv)
        depth_maps.append(depth_map)

    if len(valid_frames) == 0:
        log_message(f"No valid frames found for scene {scene_name}.", level="ERROR")
        return None

    return {
        "seq_name": scene_name,
        "points": points,
        "semantic_3d": semantic_3d,
        "instance_labels": instance_labels,
        "instance_mask_3d": instance_mask_3d,
        "instance_3d": instance_3d,
        "super_points": super_points,
        "images": np.stack(images, axis=0),
        "intrinsics": np.stack(intrinsics, axis=0),
        "extrinsics": np.stack(extrinsics, axis=0),
        "depth_maps": np.stack(depth_maps, axis=0),
        "valid_frames": valid_frames,
    }


def map_pred_inst_to_gt_pointcloud(
    points,
    super_points,
    intrinsics,
    extrinsics,
    depth_maps,
    pred_instance_maps,
    depth_tolerance=0.05,
    invisible_label=False,
    return_visible_point_mask=False,
):
    """Map predicted 2D instance masks onto the benchmark 3D point cloud."""
    num_points = points.shape[0]
    num_queries, seq_len, mask_h, mask_w = pred_instance_maps.shape
    _, depth_h, depth_w = depth_maps.shape

    _, inverse_indices = np.unique(super_points, return_inverse=True)
    num_superpoints = inverse_indices.max() + 1
    sp_votes = np.zeros((num_superpoints, num_queries, 2), dtype=np.int32)

    points_xyz = points[:, :3]
    points_homogeneous = np.hstack((points_xyz, np.ones((num_points, 1))))

    for view_id in range(seq_len):
        intrinsic = intrinsics[view_id]
        extrinsic = extrinsics[view_id]
        depth_map = depth_maps[view_id]
        instance_maps = pred_instance_maps[:, view_id, :, :]

        if extrinsic.shape == (3, 4):
            extrinsic_homo = np.vstack((extrinsic, [0, 0, 0, 1]))
        else:
            extrinsic_homo = extrinsic

        points_camera = (extrinsic_homo @ points_homogeneous.T).T[:, :3]
        points_image_coords = intrinsic @ points_camera.T
        depths_from_projection = points_image_coords[2, :]
        depths_from_projection[depths_from_projection == 0] = 1e-6

        u_coord = points_image_coords[0, :] / depths_from_projection
        v_coord = points_image_coords[1, :] / depths_from_projection

        front_mask = depths_from_projection > 0
        bounds_mask = (u_coord >= 0) & (u_coord < depth_w) & (v_coord >= 0) & (v_coord < depth_h)
        valid_mask = front_mask & bounds_mask
        if not valid_mask.any():
            continue

        u_valid = u_coord[valid_mask]
        v_valid = v_coord[valid_mask]
        if mask_h != depth_h or mask_w != depth_w:
            u_inst = u_valid * mask_w / depth_w
            v_inst = v_valid * mask_h / depth_h
        else:
            u_inst = u_valid
            v_inst = v_valid

        u_idx = np.floor(u_valid).astype(int).clip(0, depth_w - 1)
        v_idx = np.floor(v_valid).astype(int).clip(0, depth_h - 1)
        u_inst_idx = np.floor(u_inst).astype(int).clip(0, mask_w - 1)
        v_inst_idx = np.floor(v_inst).astype(int).clip(0, mask_h - 1)

        depth_from_map = depth_map[v_idx, u_idx]
        projected_depths_valid = depths_from_projection[valid_mask]
        depth_mask = np.abs(projected_depths_valid - depth_from_map) < depth_tolerance
        if not depth_mask.any():
            continue

        original_indices = np.where(valid_mask)[0][depth_mask]
        sp_indices = inverse_indices[original_indices]
        visible_u_inst = u_inst_idx[depth_mask]
        visible_v_inst = v_inst_idx[depth_mask]
        predicted_masks = instance_maps[:, visible_v_inst, visible_u_inst]
        predicted_masks_binary = (predicted_masks > 0.5).astype(np.int32)

        for query_id in range(num_queries):
            query_masks = predicted_masks_binary[query_id]
            np.add.at(sp_votes[:, query_id, 1], sp_indices, query_masks)
            np.add.at(sp_votes[:, query_id, 0], sp_indices, 1 - query_masks)

    total_votes_per_sp = sp_votes.sum(axis=(1, 2))
    visible_sp_mask = total_votes_per_sp > 0
    sp_final_masks = np.full((num_superpoints, num_queries), invisible_label, dtype=bool)
    if visible_sp_mask.any():
        sp_final_masks[visible_sp_mask] = sp_votes[visible_sp_mask, :, 1] > sp_votes[visible_sp_mask, :, 0]

    num_invisible_sp = (~visible_sp_mask).sum()
    log_message(f"Invisible superpoints: {num_invisible_sp} / {num_superpoints}, assigned to {invisible_label}")

    masks = sp_final_masks[inverse_indices].T
    visible_point_mask = visible_sp_mask[inverse_indices]
    if return_visible_point_mask:
        return masks, visible_point_mask
    return masks


def load_scene_list(dataset_root):
    split_file = "scannetv2_val.txt"
    split_path = osp.join(dataset_root, "meta_data", split_file)
    if osp.exists(split_path):
        with open(split_path, "r") as handle:
            return [line.strip() for line in handle.readlines()]

    scans_dir = osp.join(dataset_root, "scenes_2d")
    return [
        scene_name for scene_name in os.listdir(scans_dir)
        if osp.isdir(osp.join(scans_dir, scene_name)) and scene_name.startswith("scene")
    ]


def select_eval_dtype(device):
    if device.type != "cuda":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def main():
    parser = argparse.ArgumentParser(description="Evaluate instance segmentation on ScanNet or ScanNet200")
    parser.add_argument("--dataset", type=str, default="scannet", choices=sorted(DATASET_SPECS.keys()), help="Dataset to evaluate")
    parser.add_argument("--config", type=str, required=True, help="Hydra config name")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to the model checkpoint")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save evaluation results")
    parser.add_argument("--sample_num", type=int, default=-1, help="Number of scenes to evaluate (-1 for all)")
    parser.add_argument("--downsample_factor", type=int, default=20, help="Frame downsample factor")
    parser.add_argument("--mask_thr", type=float, default=0.4, help="Threshold to binarize mask predictions")
    parser.add_argument("--class_agnostic", action="store_true", help="Evaluate class-agnostic instance segmentation")
    args = parser.parse_args()

    dataset_spec = DATASET_SPECS[args.dataset]
    exp_name = args.config.replace(".yaml", "")
    if args.output_dir is None:
        args.output_dir = osp.join("logs", exp_name, "eval_results")
    if args.ckpt_path is None:
        args.ckpt_path = osp.join("logs", exp_name, "ckpts", "checkpoint.pt")

    setup_evaluation_logger(args.output_dir, f"{exp_name}.log")
    log_message("Starting instance segmentation evaluation...")
    log_message(f"Dataset: {args.dataset}")
    log_message(f"Configuration: {args.config}")
    log_message(f"Checkpoint path: {args.ckpt_path}")
    log_message("Split: val")
    log_message(f"Sample number: {args.sample_num}")
    log_message(f"Output directory: {args.output_dir}")
    log_message(f"Downsample factor: {args.downsample_factor}")
    log_message(f"Mask threshold: {args.mask_thr}")
    log_message(f"Class-agnostic evaluation: {args.class_agnostic}")
    log_message("Ignore invisible points in metric: False")

    num_stuff_cls = len(dataset_spec["stuff_class_ids"])
    bg_class_id = dataset_spec["bg_class_id"]
    invalid_semantic_ids = dataset_spec["stuff_class_ids"] + [bg_class_id]
    valid_class_ids = dataset_spec["valid_class_ids"]
    classes = dataset_spec["classes"]
    mapping = np.array(list(valid_class_ids) + [-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = select_eval_dtype(device)
    log_message(f"Using device: {device}, dtype: {dtype}")

    model, _, missing, unexpected = load_model_for_eval(exp_name, args.ckpt_path, device, dtype)
    if missing:
        log_message(f"Missing checkpoint keys: {missing}", level="WARNING")
    if unexpected:
        log_message(f"Unexpected checkpoint keys: {unexpected}", level="WARNING")

    dataset_root = dataset_spec["dataset_root"]
    scene_list = load_scene_list(dataset_root)
    if args.sample_num > 0:
        if len(scene_list) < args.sample_num:
            raise ValueError(f"Input scene count {len(scene_list)} is smaller than requested {args.sample_num}")
        scene_list = random.Random(42).sample(scene_list, args.sample_num)
    log_message(f"Found {len(scene_list)} scenes to evaluate")

    gt_semantic_masks_inst_task = []
    gt_instance_masks_inst_task = []
    pred_instance_masks_inst_task = []
    pred_instance_labels = []
    pred_instance_scores = []

    with torch.no_grad():
        for idx, scene in enumerate(scene_list):
            log_message(f"Processing scene {idx + 1}/{len(scene_list)}: {scene}")
            if idx > 0 and idx % 10 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()
                log_message(f"Cleared CUDA cache at scene {idx}")

            sample = load_single_scene_data(dataset_root, scene, args.dataset, args.downsample_factor)
            if sample is None:
                log_message(f"Skipping scene {scene} due to no valid frames.", level="ERROR")
                continue

            images = torch.from_numpy(sample["images"][None]).float().div_(255.0)
            images = images.permute(0, 1, 4, 2, 3).to(device)
            mask_pred, labels, scores, seq_len, mask_h, mask_w = infer_instance_predictions(
                model,
                images,
                dtype,
                mask_thr=args.mask_thr,
                class_agnostic=args.class_agnostic,
            )

            instance_masks = map_pred_inst_to_gt_pointcloud(
                sample["points"],
                sample["super_points"],
                sample["intrinsics"],
                sample["extrinsics"],
                sample["depth_maps"],
                mask_pred.view(-1, seq_len, mask_h, mask_w).cpu().numpy(),
                depth_tolerance=0.1,
            )

            semantic_3d_inst_task = sample["semantic_3d"].copy()
            semantic_3d_inst_task[np.isin(sample["semantic_3d"], invalid_semantic_ids)] = -1
            semantic_3d_inst_task = mapping[semantic_3d_inst_task]
            if args.class_agnostic:
                semantic_3d_inst_task[semantic_3d_inst_task >= 0] = 3

            num_instances = sample["instance_mask_3d"].shape[0]
            instance_3d_inst_task = sample["instance_mask_3d"] * np.arange(num_instances)[:, None]
            instance_3d_inst_task = instance_3d_inst_task.sum(axis=0)
            instance_3d_inst_task[sample["instance_mask_3d"].sum(axis=0) == 0] = -1

            gt_semantic_masks_inst_task.append(semantic_3d_inst_task)
            gt_instance_masks_inst_task.append(instance_3d_inst_task)

            mask_area = torch.from_numpy(instance_masks).float().sum(1) > 0
            scores = scores[mask_area]
            labels = labels[mask_area]
            instance_masks = instance_masks[mask_area.numpy()]

            pred_instance_masks_inst_task.append(torch.tensor(instance_masks))
            pred_instance_labels.append(labels)
            pred_instance_scores.append(scores)

            del images, mask_pred, labels, scores, sample
            if idx > 0 and idx % 50 == 0:
                import gc

                gc.collect()
                log_message(f"Ran garbage collection at scene {idx}")

    log_message("Running instance segmentation evaluation...")
    instance_seg_eval(
        gt_semantic_masks_inst_task,
        gt_instance_masks_inst_task,
        pred_instance_masks_inst_task,
        pred_instance_labels,
        pred_instance_scores,
        valid_class_ids=valid_class_ids[num_stuff_cls:],
        class_labels=classes[num_stuff_cls:-1],
        logger=eval_logger,
    )
    log_message("Instance segmentation evaluation completed!")


if __name__ == "__main__":
    main()
