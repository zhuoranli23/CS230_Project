from typing import Tuple

import torch
import trimesh
import math
from collections import defaultdict
import numpy as np
import hdbscan
import open3d
from kdm.data.utils import subsample_with_dumb_upsampling
from kdm.utils.pointnet import farthest_point_sample_numpy_single, farthest_point_sample, index_points


def get_filter_xyz_mask(xyz, scene_bounds):
    if len(scene_bounds) == 2:
        # e.g.,  ((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        scene_bounds = [
            [scene_bounds[0][0], scene_bounds[1][0]],
            [scene_bounds[0][1], scene_bounds[1][1]],
            [scene_bounds[0][2], scene_bounds[1][2]],
        ]

    x_mask = np.logical_and(
        xyz[:, 0] > scene_bounds[0][0],
        xyz[:, 0] < scene_bounds[0][1],
    )
    y_mask = np.logical_and(
        xyz[:, 1] > scene_bounds[1][0],
        xyz[:, 1] < scene_bounds[1][1],
    )
    z_mask = np.logical_and(
        xyz[:, 2] > scene_bounds[2][0],
        xyz[:, 2] < scene_bounds[2][1],
    )
    mask = np.logical_and(np.logical_and(x_mask, y_mask), z_mask)
    return mask


def distance_map_to_point_cloud(distances, fov, width, height):
    """Converts from a depth map to a point cloud.
    Args:
      distances: An numpy array which has the shape of (height, width) that
        denotes a distance map. The unit is meter.
      fov: The field of view of the camera in the vertical direction. The unit
        is radian.
      width: The width of the image resolution of the camera.
      height: The height of the image resolution of the camera.
    Returns:
      point_cloud: The converted point cloud from the distance map. It is a numpy
        array of shape (height, width, 3).
    """
    f = height / (2 * math.tan(fov / 2.0))
    px = np.tile(np.arange(width), [height, 1])
    x = (2 * (px + 0.5) - width) / f * distances / 2
    py = np.tile(np.arange(height), [width, 1]).T
    y = (2 * (py + 0.5) - height) / f * distances / 2
    point_cloud = np.stack((x, y, distances), axis=-1)
    return point_cloud


def depth_to_int(depth, min_depth, max_depth):
    assert depth.dtype == np.float32, "depth image is not np.float32, cannot be converted to int img"
    depth = np.clip(depth, min_depth, max_depth)
    depth_min = np.min(depth)
    depth_max = np.max(depth)
    # normalized 0 - 1
    depth = (depth - depth_min) / (depth_max - depth_min)
    depth = depth * 60000
    depth = depth.astype(np.uint16)
    return depth, depth_min, depth_max


def depth_from_int(depth, depth_min, depth_max):
    depth = depth.astype(np.float32) / 60000
    depth = depth * (depth_max - depth_min) + depth_min
    return depth


def convert_rgbd_img_to_pc(rgb, depth, intrinsic, extrinsic,
                           raw_depth_scale, raw_depth_trunc,
                           tf_base_world=None):
    """

    :param rgb:
    :param depth:
    :param intrinsic:
    :param extrinsic: tf_world_cam
    :param fov:
    :param img_size:
    :return:
    """

    # important
    depth = depth / raw_depth_scale
    depth = np.clip(depth, 0, raw_depth_trunc)

    img_size = rgb.shape[:2]

    # compute fov from the intrinsic
    fov = 2 * np.arctan(img_size[0] / (2 * intrinsic[0, 0]))
    # convert depth to point cloud
    xyz = distance_map_to_point_cloud(depth, fov, img_size[1], img_size[0])
    xyz = xyz.reshape(-1, 3)
    if tf_base_world is None:
        tf = extrinsic
    else:
        # transform to base <-- tf_base_world @ tf_world_cam
        tf = tf_base_world @ extrinsic
    xyz = trimesh.transform_points(xyz, tf)
    rgb = rgb.reshape(-1, 3)
    xyzrgb = np.concatenate([xyz, rgb], axis=1)
    return xyzrgb



def convert_rgbd_imgs_to_3d_positions(
    depth_cams,
    rgb_cams,
    transformations,
    intrinsic_matrices,
    raw_depth_scale,
    raw_depth_trunc,
    img_size,
    tf_base_world,
    view_count=4,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    view_ids = list(range(view_count))

    xyzrgb_cams = []
    rgb_imgs = []

    for view_id in view_ids:
        depth = depth_cams[view_id]

        # important:
        depth = depth / raw_depth_scale
        depth = np.clip(depth, 0, raw_depth_trunc)

        rgb = rgb_cams[view_id]
        intrinsic = intrinsic_matrices[view_id]
        extrinsic = transformations[view_id]  # tf_world_cam
        # compute fov from the intrinsic
        fov = 2 * np.arctan(img_size[0] / (2 * intrinsic[0, 0]))
        # convert depth to point cloud
        xyz = distance_map_to_point_cloud(depth, fov, img_size[1], img_size[0])
        xyz = xyz.reshape(-1, 3)
        # transform to base <-- tf_base_world @ tf_world_cam
        tf = tf_base_world @ extrinsic
        xyz = trimesh.transform_points(xyz, tf)

        img_shape = rgb.shape
        rgb_imgs.append(rgb)
        xyzrgb_cams.append(xyz.reshape(img_shape))

    return np.array(xyzrgb_cams), np.array(rgb_imgs)


def remove_outliers(xyzrgb, nb_neighbors=20, std_ratio=2.0, print_progress=False):
    # remove outliers
    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(xyzrgb[:, :3])
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors, std_ratio, print_progress)
    xyzrgb = xyzrgb[ind]
    return xyzrgb


def convert_segment_rgb_depth_imgs_to_xyzrgb(
    session_h5_filename,
    depth_cams,
    rgb_cams,
    transformations,
    intrinsic_matrices,
    seg_imgs,
    robot_urdf,
    q,
    gripper_width,
    tf_base_world,
    # below should load from config
    seg_ids,
    camera_ids,
    num_pc_pts,
    num_pc_pts_per_object,
    num_pc_pts_per_object_before_processing,
    raw_depth_scale,
    raw_depth_trunc,
    img_size,
    scene_bounds,
    get_obj_pcs,
    use_clustering_to_remove_outliers,
    cluster_min_size,
    cluster_min_samples,
    cluster_selection_epsilon,
    allow_single_cluster,
    cluster_algorithm,
    cluster_leaf_size,
    cluster_approx_min_span_tree,
    use_robot_mask,
    robot_distance_threshold,
    debug=True,
    debug_post_processing=False,
    subsampling_method="random",
    use_binary_mask=False,
    **kwargs,
):
    view_ids = camera_ids

    xyzrgb_cams = []
    obj_to_xyzrgb_cams = defaultdict(list)
    for view_id in view_ids:
        depth = depth_cams[view_id]

        # important:
        depth = depth / raw_depth_scale
        depth = np.clip(depth, 0, raw_depth_trunc)

        rgb = rgb_cams[view_id]
        intrinsic = intrinsic_matrices[view_id]
        extrinsic = transformations[view_id]  # tf_world_cam
        # compute fov from the intrinsic
        fov = 2 * np.arctan(img_size[0] / (2 * intrinsic[0, 0]))
        # convert depth to point cloud
        xyz = distance_map_to_point_cloud(depth, fov, img_size[1], img_size[0])
        xyz = xyz.reshape(-1, 3)
        # transform to base <-- tf_base_world @ tf_world_cam
        tf = tf_base_world @ extrinsic
        xyz = trimesh.transform_points(xyz, tf)
        rgb = rgb.reshape(-1, 3)
        xyzrgb = np.concatenate([xyz, rgb], axis=1)

        xyzrgb_cams.append(xyzrgb)

        if get_obj_pcs:
            seg_img = seg_imgs[view_id]
            if use_binary_mask:
                for seg_id in seg_ids:
                    obj_mask = seg_img[:, :, seg_id] == 1
                    obj_mask = obj_mask.reshape(-1)
                    if np.sum(obj_mask) != 0:
                        obj_xyzrgb = xyzrgb[obj_mask]
                        obj_to_xyzrgb_cams[seg_id].append(obj_xyzrgb)
            else:
                for seg_id in seg_ids:
                    obj_mask = seg_img.reshape(-1) == seg_id
                    if np.sum(obj_mask) != 0:
                        obj_xyzrgb = xyzrgb[obj_mask]
                        obj_to_xyzrgb_cams[seg_id].append(obj_xyzrgb)

        # # # # debug:
        # print(f"view_id: {view_id}")
        # trimesh.PointCloud(xyzrgb[:, :3], colors=xyzrgb[:, 3:]).show()

    # combine all views
    scene_xyzrgb = np.concatenate(xyzrgb_cams, axis=0)
    workspace_mask = get_filter_xyz_mask(scene_xyzrgb[:, :3], scene_bounds)
    if np.sum(workspace_mask) == 0:
        raise ValueError(f"{session_h5_filename} - No points found in workspace")
    scene_xyzrgb = scene_xyzrgb[workspace_mask]

    # trimesh.PointCloud(scene_xyzrgb[:, :3], colors=scene_xyzrgb[:, 3:]).show()
    # debug_xyzrgb = torch.from_numpy(scene_xyzrgb).unsqueeze(0)
    # fps_idx = farthest_point_sample(xyz=debug_xyzrgb[:, :, :3], npoint=10000)
    # debug_xyzrgb = index_points(debug_xyzrgb, fps_idx)
    # debug_xyzrgb = debug_xyzrgb[0].numpy()
    # print(debug_xyzrgb.shape)
    # trimesh.PointCloud(debug_xyzrgb[:, :3], colors=debug_xyzrgb[:, 3:]).show()

    # import fpsample
    # debug_xyzrgb = scene_xyzrgb
    # fps_idx = fpsample.bucket_fps_kdline_sampling(debug_xyzrgb[:, :3], 10000, h=7, start_idx=0)
    # debug_xyzrgb = debug_xyzrgb[fps_idx]
    # trimesh.PointCloud(debug_xyzrgb[:, :3], colors=debug_xyzrgb[:, 3:]).show()

    if get_obj_pcs:
        original_scene_xyzrgb = scene_xyzrgb.copy()

    if use_robot_mask:
        # filter robot
        try:
            processed_scene_xyzrgb = subsample_with_dumb_upsampling(scene_xyzrgb, int(num_pc_pts * 1.2), method=subsampling_method).astype(np.float32)
            wo_robot_mask = robot_urdf.get_filter_robot_mask(
                processed_scene_xyzrgb[:, :3], q, gripper_width, distance_threshold=robot_distance_threshold
            )
            # trimesh.PointCloud(obj_xyzrgb[:, :3], colors=obj_xyzrgb[:, 3:]).show()
            processed_scene_xyzrgb = processed_scene_xyzrgb[wo_robot_mask]
        except Exception as e:
            print(f"{session_h5_filename} - error filtering robot for scene")
            print(e)
            processed_scene_xyzrgb = []
        if len(processed_scene_xyzrgb) == 0:
            if debug:
                print(f"{session_h5_filename} - no points found for after robot mask")
            processed_scene_xyzrgb = np.zeros((num_pc_pts, 6), dtype=np.float32)
        else:
            processed_scene_xyzrgb = subsample_with_dumb_upsampling(processed_scene_xyzrgb, num_pc_pts, method=subsampling_method).astype(np.float32)
    else:
        processed_scene_xyzrgb = subsample_with_dumb_upsampling(scene_xyzrgb, num_pc_pts, method=subsampling_method).astype(np.float32)

    if debug_post_processing:
        print("show pc")
        if use_robot_mask:
            print("after filtering robot")
        trimesh.PointCloud(processed_scene_xyzrgb[:, :3], colors=processed_scene_xyzrgb[:, 3:]).show()

    obj_xyzrgbs = []
    if get_obj_pcs:
        scene_xyzrgb = original_scene_xyzrgb
        for seg_id in seg_ids:
            # no pts from any view
            if len(obj_to_xyzrgb_cams[seg_id]) == 0:
                if debug:
                    print(f"{session_h5_filename} - no points found for seg {seg_id}")
                obj_xyzrgb = np.zeros((num_pc_pts_per_object, 6), dtype=np.float32)
                obj_xyzrgbs.append(obj_xyzrgb)
                continue

            # combine all views
            obj_xyzrgb = np.concatenate(obj_to_xyzrgb_cams[seg_id], axis=0)
            if debug_post_processing:
                print("before processing, segmented pc for seg_id {} has {} points".format(seg_id, len(obj_xyzrgb)))
            workspace_mask = get_filter_xyz_mask(obj_xyzrgb[:, :3], scene_bounds)
            # no pts in workspace
            if np.sum(workspace_mask) == 0:
                if debug:
                    print(f"{session_h5_filename} - no points found for seg {seg_id} after workspace mask")
                obj_xyzrgb = np.zeros((num_pc_pts_per_object, 6), dtype=np.float32)
                obj_xyzrgbs.append(obj_xyzrgb)
                continue
            obj_xyzrgb = obj_xyzrgb[workspace_mask]

            # we subsample to make following processing faster
            if num_pc_pts_per_object_before_processing is not None:
                if len(obj_xyzrgb) > num_pc_pts_per_object_before_processing:
                    obj_xyzrgb = subsample_with_dumb_upsampling(obj_xyzrgb, num_pc_pts_per_object_before_processing, method=subsampling_method)

            if debug_post_processing:
                print(f"show segmented pc for seg_id: {seg_id}")
                trimesh.PointCloud(obj_xyzrgb[:, :3], colors=obj_xyzrgb[:, 3:]).show()

            if use_robot_mask:
                # filter robot
                try:
                    wo_robot_mask = robot_urdf.get_filter_robot_mask(
                        obj_xyzrgb[:, :3], q, gripper_width, distance_threshold=robot_distance_threshold
                    )
                    # trimesh.PointCloud(obj_xyzrgb[:, :3], colors=obj_xyzrgb[:, 3:]).show()
                    obj_xyzrgb = obj_xyzrgb[wo_robot_mask]
                except Exception as e:
                    print(f"{session_h5_filename} - error filtering robot for seg {seg_id}")
                    print(e)
                    obj_xyzrgb = []
                if len(obj_xyzrgb) == 0:
                    if debug:
                        print(f"{session_h5_filename} - no points found for seg {seg_id} after robot mask")
                    obj_xyzrgb = np.zeros((num_pc_pts_per_object, 6), dtype=np.float32)
                    obj_xyzrgbs.append(obj_xyzrgb)
                    continue
                if debug_post_processing:
                    print("show segmented pc after filtering robot")
                    trimesh.PointCloud(obj_xyzrgb[:, :3], colors=obj_xyzrgb[:, 3:]).show()

            if use_clustering_to_remove_outliers:
                # # scikit
                # eps = 0.05
                # min_samples = 100
                # dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(obj_xyzrgb[:, :3])
                # labels = dbscan.labels_
                # unique_labels = np.unique(labels)
                #
                # if len(unique_labels) == 1 and unique_labels[0] == -1:
                #     print("No clusters found")
                # else:
                #     labels = labels + 1  # bincount requires non-negative integers
                #     max_cluster_mask = labels == np.argmax(np.bincount(labels))
                #     obj_xyzrgb = obj_xyzrgb[max_cluster_mask]
                try:
                    # hdbscan
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=cluster_min_size,
                        min_samples=cluster_min_samples,
                        cluster_selection_epsilon=cluster_selection_epsilon,
                        allow_single_cluster=allow_single_cluster,
                        algorithm=cluster_algorithm,
                        leaf_size=cluster_leaf_size,
                        approx_min_span_tree=cluster_approx_min_span_tree,
                    )
                    labels = clusterer.fit_predict(obj_xyzrgb[:, :3])
                    labels = labels + 1
                    max_cluster_mask = labels == np.argmax(np.bincount(labels))
                    obj_xyzrgb = obj_xyzrgb[max_cluster_mask]
                except Exception as e:
                    print(f"{session_h5_filename} - error clustering for seg {seg_id}")
                    print(e)
                    obj_xyzrgb = []
                if len(obj_xyzrgb) == 0:
                    if debug:
                        print(f"{session_h5_filename} - no points found for seg {seg_id} after clustering")
                    obj_xyzrgb = np.zeros((num_pc_pts_per_object, 6), dtype=np.float32)
                    obj_xyzrgbs.append(obj_xyzrgb)
                    continue

                if debug_post_processing:
                    trimesh.PointCloud(obj_xyzrgb[:, :3], colors=obj_xyzrgb[:, 3:]).show()

            obj_xyzrgb = subsample_with_dumb_upsampling(obj_xyzrgb, num_pc_pts_per_object, method=subsampling_method).astype(np.float32)
            obj_xyzrgbs.append(obj_xyzrgb)

    return processed_scene_xyzrgb, obj_xyzrgbs
