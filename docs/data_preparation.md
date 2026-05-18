# Prepare ScanNet Data for SegVGGT Evaluation

Data preparation consists of two parts: 3D annotations and 2D images.

## Prepare 3D annotations

For the preprocessing of 3D annotations, we mainly follow the procedure in [OneFormer3D](https://github.com/filaPro/oneformer3d/blob/main/data/scannet/README.md) and [SegDINO3D](https://github.com/IDEA-Research/SegDINO3D/blob/main/data/readme.md).

The current repository does not provide a full standalone pipeline to generate all ScanNet / ScanNet200 3D benchmark files from scratch. In practice, you can prepare the processed 3D annotations by following the external preprocessing instructions above, and then link or move the resulting files into the `data_processing` directory expected by SegVGGT evaluation.

For the evaluation code, the required 3D files are:

- `points/{scene_name}.bin`
- `semantic_mask/{scene_name}.bin`
- `instance_mask/{scene_name}.bin`
- `super_points/{scene_name}.bin`
- `meta_data/scannetv2_val.txt`

After preprocessing, the target layout for ScanNet should be:

```shell
data_processing/scannet/
├── meta_data/
│   └── scannetv2_val.txt
├── points/
│   ├── sceneXXXX_XX.bin
│   └── ...
├── semantic_mask/
│   ├── sceneXXXX_XX.bin
│   └── ...
├── instance_mask/
│   ├── sceneXXXX_XX.bin
│   └── ...
└── super_points/
    ├── sceneXXXX_XX.bin
    └── ...
```

For ScanNet200, prepare the same structure under:

```shell
data_processing/scannet200/
├── meta_data/
├── points/
├── semantic_mask/
├── instance_mask/
└── super_points/
```

In other words, OneFormer3D / SegDINO3D can be used as references for
preparing the processed 3D benchmark files, while SegVGGT expects the final
outputs to be organized under `data_processing/scannet/` or
`data_processing/scannet200/`.

## Prepare 2D images

SegVGGT evaluation expects multi-view RGB-D frames and camera parameters under `data_processing/scannet/scenes_2d/` for ScanNet and `data_processing/scannet200/scenes_2d/` for ScanNet200.

According to the official [ScanNet repository](https://github.com/ScanNet/ScanNet), the raw scene data is stored in `sceneXXXX_XX.sens`, which contains RGB frames, depth frames, camera poses, and camera intrinsics. The `scenes_2d` directory used by SegVGGT is the extracted per-frame version of this raw data.

The current repository does not provide its own ScanNet extraction tool. In practice, you can use the official ScanNet `SensReader` tools, or any equivalent preprocessing pipeline, to export per-frame RGB images, depth maps, poses, and intrinsics from the raw `.sens` files.

For each scene, the target layout is:

```shell
data_processing/scannet/scenes_2d/sceneXXXX_XX/
├── color/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
├── depth/
│   ├── 0.png
│   ├── 1.png
│   └── ...
├── pose/
│   ├── 0.txt
│   ├── 1.txt
│   └── ...
└── intrinsic/
    ├── intrinsic_color.txt
    └── intrinsic_depth.txt
```

The public instance evaluation code reads the following files:

- `color/{frame_id}.jpg`
- `depth/{frame_id}.png`
- `pose/{frame_id}.txt`
- `intrinsic/intrinsic_depth.txt`

For ScanNet200, the 2D preparation is the same, since ScanNet200 reuses the same raw ScanNet RGB-D sequences. The only difference is the processed benchmark root:

```shell
data_processing/scannet200/scenes_2d/sceneXXXX_XX/
```

In other words, ScanNet and ScanNet200 share the same RGB, depth, pose, and intrinsic files. What changes between the two benchmarks is the processed 3D annotation set, not the original 2D frames.

Notes:

- Keep the original frame numbering from ScanNet, for example `0.jpg`, `1.jpg`, ..., and the matching `0.png`, `0.txt`, ...
- `intrinsic_depth.txt` is required because evaluation projects the 3D point cloud into the depth image space.
- Keep the exported directory structure unchanged after extraction.
- Frames with invalid poses do not need to be removed manually. The evaluation code checks pose validity and skips broken frames automatically.
