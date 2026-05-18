# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from VGGT (https://github.com/facebookresearch/vggt).
#
# SegVGGT
# url: https://github.com/IDEA-Research/SegVGGT
# Copyright (c) 2026 IDEA. All Rights Reserved.

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from segvggt.models.aggregator import Aggregator
from segvggt.heads.camera_head import CameraHead
from segvggt.heads.dpt_head import DPTHead
from segvggt.heads.track_head import TrackHead
from segvggt.heads.semantic_head import SemanticHead

class SegVGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, enable_camera=True, enable_point=True, enable_depth=True, enable_track=True, enable_semantic=None, 
                 return_feature_maps_down_ratio=None, enable_instance_seg=False, instance_query_num=400, instance_query_dim=None, 
                 cross_block_layers=None, instance_cls_hidden_dim=32, cross_block_params=None, use_lora=False, lora_config=None, 
                 semantic_maps_down_ratio=1, query_self_attention=False, query_sa_layers=None, query_sa_params=None, 
                 supervise_attend_frame=False):
        super().__init__()

        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim, enable_instance_seg=enable_instance_seg, 
                                     instance_query_num=instance_query_num, instance_query_dim=instance_query_dim, cross_block_layers=cross_block_layers, 
                                     cross_block_params=cross_block_params, use_lora=use_lora, lora_config=lora_config, 
                                     query_self_attention=query_self_attention, query_sa_layers=query_sa_layers, query_sa_params=query_sa_params, 
                                     supervise_attend_frame=supervise_attend_frame)

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None

        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None

        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1") if enable_depth else None

        self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_track else None

        if enable_semantic is not None:
            assert enable_semantic in [20, 200], "Only support 20(ScanNetv2) or 200(ScanNet200) semantic classes."
            self.semantic_head = SemanticHead(dim_in=2 * embed_dim, output_dim=enable_semantic + 1 + 1,
                semantic_maps_down_ratio=semantic_maps_down_ratio, return_feature_maps_down_ratio=return_feature_maps_down_ratio, 
                enable_instance_seg=enable_instance_seg, instance_cls_hidden_dim=instance_cls_hidden_dim, 
                instance_cls_input_dim=128)
        else:
            self.semantic_head = None

        if enable_instance_seg:
            assert (enable_semantic is not None) and (return_feature_maps_down_ratio is not None), "To enable instance segmentation branch, semantic segmentation branch with return_feature_maps_down_ratio must be enabled."
        self.use_lora = use_lora

    def forward(self, images: torch.Tensor, query_points: torch.Tensor = None):
        """
        Forward pass of the SegVGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """        
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
            
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        if self.aggregator.enable_instance_seg:
            aggregated_tokens_list, patch_start_idx, instance_queries, attn_frame_mean_list = self.aggregator(images)
        else:
            aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list
                
            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                if self.point_head.return_feature_maps_down_ratio is None:
                    pts3d, pts3d_conf = self.point_head(
                        aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                else:
                    pts3d, pts3d_conf, _ = self.point_head(
                        aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.semantic_head is not None:
                if self.semantic_head.return_feature_maps_down_ratio is None:
                    _, _ = self.semantic_head(
                        aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                else:
                    _, _, semantic_feature_maps = self.semantic_head(
                        aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                    predictions["semantic_feature_maps"] = semantic_feature_maps    # (B, S, h, w, D), downsampled semantic feature maps

        if self.track_head is not None and query_points is not None:
            track_list, vis, conf = self.track_head(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
            )
            predictions["track"] = track_list[-1]  # track of the last iteration
            predictions["vis"] = vis
            predictions["conf"] = conf

        if not self.training:
            predictions["images"] = images  # store the images for visualization during inference

        if self.aggregator.enable_instance_seg:
            instance_queries_for_mask = self.aggregator.instance_queries_proj(instance_queries)  # (B, instance_query_num, D)
            predictions["instance_maps"] = torch.einsum('bnd, bshwd -> bn shw', instance_queries_for_mask, semantic_feature_maps)  # (B, instance_query_num, S, h, w)
            predictions["instance_labels"] = self.semantic_head.scratch.output_instance(instance_queries_for_mask)  # (B, instance_query_num, num_instance_classes + 1)

            if ("attn_frame_mean" not in predictions) and len(attn_frame_mean_list) > 0:
                predictions["attn_frame_mean"] = torch.stack(attn_frame_mean_list, dim=0)  # (L, B, instance_query_num, S)

        return predictions
