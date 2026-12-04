# import sys
# sys.path.append("../../")
import trimesh
from scipy.spatial import KDTree
from kdm.urdfpy.urdf import URDF

class RobotURDF:

    def __init__(self, urdf_filename, use_collision=False):
        self.robot = URDF.load(urdf_filename)
        self.use_collision = use_collision

    def get_robot_mesh(self, q, gripper_width):
        cfg = {'panda_finger_joint1': gripper_width / 2.0}
        for ji in range(7):
            cfg[f'panda_joint{ji + 1}'] = q[ji]

        if self.use_collision:
            fk = self.robot.collision_trimesh_fk(cfg=cfg)
        else:
            fk = self.robot.visual_trimesh_fk(cfg=cfg)

        robot_scene = trimesh.Scene()
        for tm in fk:
            pose = fk[tm]
            mesh = tm
            # mesh.show()
            transformed_mesh = mesh.copy()
            transformed_mesh.apply_transform(pose)
            robot_scene.add_geometry(transformed_mesh)

        robot_mesh = trimesh.util.concatenate(robot_scene.dump())
        return robot_mesh

    def get_filter_robot_mask(self, xyz, q, gripper_width, distance_threshold=0.03):
        cfg = {'panda_finger_joint1': gripper_width / 2.0}
        for ji in range(7):
            cfg[f'panda_joint{ji + 1}'] = q[ji]

        if self.use_collision:
            fk = self.robot.collision_trimesh_fk(cfg=cfg)
        else:
            fk = self.robot.visual_trimesh_fk(cfg=cfg)

        robot_scene = trimesh.Scene()
        for tm in fk:
            pose = fk[tm]
            mesh = tm
            # mesh.show()
            transformed_mesh = mesh.copy()
            transformed_mesh.apply_transform(pose)
            robot_scene.add_geometry(transformed_mesh)

        robot_mesh = trimesh.util.concatenate(robot_scene.dump())
        tree = KDTree(robot_mesh.vertices)
        distances, indices = tree.query(xyz[:, :3])
        wo_robot_mask = distances > distance_threshold
        return wo_robot_mask