import numpy as np


def get_seg_label_mapping():
    """
    mapping the class ids from 0-40(nyu40id) to 0-20
    """
    bg_class_id = 20
    seg_label_mapping = np.ones(41 + 1, dtype=np.int64) * bg_class_id  # bg or stuffs are set as bg_class_id.
    seg_valid_cat_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]  # valid category ids in scannet.
    for cls_idx, cat_id in enumerate(seg_valid_cat_ids):
        seg_label_mapping[cat_id] = cls_idx
    return seg_label_mapping


def get_seg_label_mapping_scannet200():
    """
    mapping the class ids from id to 0-200
    """
    bg_class_id = 200
    seg_label_mapping = np.ones(1357 + 1, dtype=np.int64) * bg_class_id  # bg or stuffs are set as bg_class_id.
    seg_valid_cat_ids = [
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
        1186, 1187, 1188, 1189, 1190, 1191]  # valid category ids in scannet200.
    for cls_idx, cat_id in enumerate(seg_valid_cat_ids):
        seg_label_mapping[cat_id] = cls_idx
    return seg_label_mapping


def adjust_class_ids(semantic_masks):
    """
    Swap between chair and floor.
    mapping classes from 1~1191 to 0-199 of all fg objects (including stuffs)
    """
    seg_label_mapping = get_seg_label_mapping_scannet200()
    # 1. Swap chair and floor.
    mask = semantic_masks.copy()
    mask[semantic_masks == 2] = 3
    mask[semantic_masks == 3] = 2
    semantic_masks = mask

    # 2. Map to 0-200
    semantic_masks = seg_label_mapping[semantic_masks]
    return semantic_masks


def create_color_palette():
    # color palette for 20 classes[0-19] + 1 background[20]
    return [
       (174, 199, 232),		# wall
       (152, 223, 138),		# floor
       (31, 119, 180), 		# cabinet
       (255, 187, 120),		# bed
       (188, 189, 34), 		# chair
       (140, 86, 75),  		# sofa
       (255, 152, 150),		# table
       (214, 39, 40),  		# door
       (197, 176, 213),		# window
       (148, 103, 189),		# bookshelf
       (196, 156, 148),		# picture
       (23, 190, 207), 		# counter
       (247, 182, 210),		# desk
       (219, 219, 141),		# curtain
       (255, 127, 14), 		# refrigerator
       (158, 218, 229),		# shower curtain
       (44, 160, 44),  		# toilet
       (112, 128, 144),		# sink
       (227, 119, 194),		# bathtub
       (82, 84, 163),  		# otherfurn
       (0, 0, 0),           # unannotated (background)
    ]


def bilinear_interpolate(feature_map, u, v):
    """
    Performs bilinear interpolation for a batch of coordinates.
    
    Args:
        feature_map (numpy.ndarray): (H, W, C) feature map.
        u (numpy.ndarray): (K,) array of u coordinates (float).
        v (numpy.ndarray): (K,) array of v coordinates (float).
        
    Returns:
        numpy.ndarray: (K, C) array of interpolated features.
    """
    H, W, C = feature_map.shape
    
    # Get the four nearest integer coordinates
    u0 = np.floor(u).astype(int)
    u1 = u0 + 1
    v0 = np.floor(v).astype(int)
    v1 = v0 + 1
    
    # Clip coordinates to be within image bounds
    u0 = np.clip(u0, 0, W - 1)
    u1 = np.clip(u1, 0, W - 1)
    v0 = np.clip(v0, 0, H - 1)
    v1 = np.clip(v1, 0, H - 1)
    
    # Get features at the four corner points
    f_00 = feature_map[v0, u0]
    f_01 = feature_map[v0, u1]
    f_10 = feature_map[v1, u0]
    f_11 = feature_map[v1, u1]
    
    # Calculate interpolation weights
    wu = (u - u0).reshape(-1, 1)
    wv = (v - v0).reshape(-1, 1)
    
    # Perform interpolation
    f_top = (1 - wu) * f_00 + wu * f_01
    f_bottom = (1 - wu) * f_10 + wu * f_11
    interpolated_features = (1 - wv) * f_top + wv * f_bottom
    
    return interpolated_features