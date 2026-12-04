import numpy as np
import open3d


def annotate_keypoints(xyz, return_idx=False):
    print("use Shift + Left Click to select points")
    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(xyz)

    vis = open3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    print(vis.get_picked_points())  # [84, 119, 69]
    picked_pts = [xyz[i].tolist() for i in vis.get_picked_points()]
    picked_pts = np.array(picked_pts)

    if return_idx:
        return picked_pts, vis.get_picked_points()
    else:
        return picked_pts