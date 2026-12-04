import numpy as np
from typing import List, Tuple, Union
import torch
from torch_cluster import fps as fps_cluster
from scipy.spatial.transform import Rotation as R

def sample_rot_perturb(scale: float, normal: bool=False) -> np.ndarray:
    if normal:
        small_rpy = scale * np.random.normal(size=(3,))
    else:
        small_rpy = scale * (np.random.random(3) - 0.5)
    return small_rpy


def sample_trans_perturb(scale: float, normal: bool=False) -> np.ndarray:
    if normal:
        small_trans = scale * np.random.normal(size=(3,))
    else:
        small_trans = scale * (np.random.random(3) - 0.5)
    return small_trans


def center_pcd(pcd: np.ndarray, ref_pcd: np.ndarray=None) -> np.ndarray:
    """
    Args:
        pcd (np.ndarray): Point cloud to center, either N x 3 or B x N x 3
        ref_pcd (np.ndarray): Point cloud whose mean should be used to center,
            either N x 3 or B x N x 3. If None, will use pcd as the reference

    Returns:
        np.ndarray: Centered point clouds, either N x 3 or B x N x 3
    """
    if ref_pcd is None:
        ref_pcd = pcd

    if ref_pcd.ndim < 3:
        pcd_means = np.mean(ref_pcd, 0)
    else:
        pcd_means = np.mean(ref_pcd, 1)

    if pcd.ndim < 3:
        # a single N x 3 point cloud
        return pcd - pcd_means
    else:
        # over a batch, B x N x 3 point clouds
        return pcd - pcd_means


def transform_pcd(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
    if pcd.shape[1] != 4:
        pcd = np.concatenate((pcd, np.ones((pcd.shape[0], 1))), axis=1)
    pcd_new = np.matmul(transform, pcd.T)[:-1, :].T
    return pcd_new


def transform_pcd_torch(pcd, transform):
    if pcd.dim() < 3:
        if pcd.shape[1] != 4:
            ones = torch.ones((pcd.shape[0], 1)).float().to(pcd.device)
            pcd = torch.cat((pcd, ones), dim=1)
        pcd_new = torch.matmul(transform, pcd.T)[:-1, :].T
    else:
        if pcd.shape[2] != 4:
            ones = torch.ones((pcd.shape[0], pcd.shape[1]))[:, :, None].float().to(pcd.device)
            pcd = torch.cat((pcd, ones), dim=2)
        pcd = pcd.transpose(1, 2)
        pcd_new = torch.matmul(transform, pcd)
        pcd_new = pcd_new.transpose(2, 1)[:, :, :-1]
    return pcd_new

def rotate_pcd_center(
        pcd: np.ndarray, rot_mat: np.ndarray,
        pcd_ref: np.ndarray=None, leave_centered: bool=False,
        pcd_mean: np.ndarray=None) -> np.ndarray:
    """
    Applied a rotation about the centroid of a point cloud

    Args:
        pcd (np.ndarray): N x 3
        rot_mat (np.ndarray): 3 x 3

    Returns:
        np.ndarray: N x 3
    """
    if pcd_mean is None:
        if pcd_ref is None:
            pcd_ref = pcd
        pcd_mean = np.mean(pcd_ref, axis=0)
    pcd_cent = pcd - pcd_mean
    pcd_cent_rot = np.matmul(rot_mat, pcd_cent.T).T
    if leave_centered:
        return pcd_cent_rot
    pcd_new = pcd_cent_rot + pcd_mean
    return pcd_new


def form_tf_mat_cent_pcd_rot(tf_mat: np.ndarray, pcd: np.ndarray) -> np.ndarray:
    """
    Create 4x4 homogenous transformation matrix that rotates a point cloud
    in place and then translates the rotated shape. This occurs by mean-centering,
    rotating, and then translating back + adding an additional traslation

    Args:
        tf_mat (np.ndarray): 4x4
        pcd (np.ndarray): Nx3

    Returns:
        np.ndarray: 4x4
    """
    tf1 = np.eye(4)
    tf1[:-1, -1] = -1.0 * np.mean(pcd, axis=0)
    tf2 = np.eye(4)
    tf2[:-1, :-1] = tf_mat[:-1, :-1]
    tf3 = np.eye(4)
    tf3[:-1, -1] = np.mean(pcd, axis=0) + tf_mat[:-1, -1]

    tf_full = np.matmul(tf3, np.matmul(tf2, tf1))

    return tf_full


def crop_pcd(
        raw_pts: np.ndarray,
        x: List[float]=[0.0, 0.7],
        y: List[float]=[-0.4, 0.4],
        z: List[float]=[0.9, 1.5]) -> np.ndarray:
    npw = np.where(
            (raw_pts[:, 0] > min(x)) & (raw_pts[:, 0] < max(x)) &
            (raw_pts[:, 1] > min(y)) & (raw_pts[:, 1] < max(y)) &
            (raw_pts[:, 2] > min(z)) & (raw_pts[:, 2] < max(z)))
    return raw_pts[npw[0], :]


def downsample_pcd_perm(
        pcd: np.ndarray,
        n_pts: int,
        rix: np.ndarray=None,
        return_perm: bool=False) -> Union[np.ndarray, Tuple[np.ndarray]]:
    """
    Downsample a 3D point cloud by uniformly sampling point indices

    Args:
        pcd (np.ndarray): Nx3
        n_pts (int): Number of points to select
        rix (np.ndarray): Array of integers that are pre-computed
        return_perm (bool): If True, also output the
    """
    if rix is None:
        rix = np.random.permutation(pcd.shape[0])
    pcd_ds = pcd[rix[:n_pts]]
    if return_perm:
        return pcd_ds, rix
    return pcd_ds


def check_enough_points(pcd: np.ndarray, n_pts: int) -> np.ndarray:
    if pcd.shape[0] < n_pts:
        while True:
            rand_rix = np.random.permutation(pcd.shape[0])
            rnd_pts = pcd[rand_rix[:100]]
            pcd = np.concatenate([pcd, rnd_pts], axis=0)

            if pcd.shape[0] >= n_pts:
                break
    return pcd


def fps(data, number, batch=None, random_start=False, return_idx=False):
    '''
    Furthest point sampling.

        data B N 3
        number int
        batch B*N 1 (batch index for each point in the flattened input)
    '''
    # torch geometric batching version
    bs, n_pts, pt_dim = data.shape[0], data.shape[1], data.shape[2]
    ratio = float(number / n_pts * 1.0)

    # flatten data, supposing we have the batch tensor to index
    fps_idx = fps_cluster(data.reshape(-1, pt_dim), batch=batch, ratio=ratio, random_start=random_start)
    fps_data = data.reshape(-1, pt_dim)[fps_idx].reshape(bs, -1, pt_dim)
    if return_idx:
        out_idx = fps_idx.reshape(bs, -1) % n_pts
        return fps_data, out_idx
    else:
        return fps_data


class FPSDownSample:
    def __init__(self, num_group):
        self.num_group = num_group

    def forward(self, xyz, return_idx=False):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape

        # fps the centers out

        batch_idx = torch.arange(0, batch_size)  # ints from 0 to batch_size
        batch_idx = batch_idx[:, None].repeat(1, num_points)  # expand to have a batch index for each point
        batch_idx = batch_idx.view(-1).long().cuda()  # flatten

        # pass in points to group, number of groups, and batch index of the point cloud (will be flattened in fps)
        out_fps = fps(xyz, self.num_group, batch=batch_idx, return_idx=return_idx)  # B G 3

        downsampled_idx = None
        if return_idx:
            downsampled_xyz, downsampled_idx = out_fps
        else:
            downsampled_xyz = out_fps

        if return_idx:
            return downsampled_xyz, downsampled_idx
        else:
            return downsampled_xyz


def fps_downsample(xyz, num_group, return_idx=False):
    '''
        input: B N 3
        ---------------------------
        output: B G M 3
        center : B G 3
    '''
    batch_size, num_points, _ = xyz.shape

    # fps the centers out
    batch_idx = torch.arange(0, batch_size)  # ints from 0 to batch_size
    batch_idx = batch_idx[:, None].repeat(1, num_points)  # expand to have a batch index for each point
    batch_idx = batch_idx.view(-1).long().cuda()  # flatten

    # pass in points to group, number of groups, and batch index of the point cloud (will be flattened in fps)
    out_fps = fps(xyz, num_group, batch=batch_idx, return_idx=return_idx)  # B G 3

    downsampled_idx = None
    if return_idx:
        downsampled_xyz, downsampled_idx = out_fps
    else:
        downsampled_xyz = out_fps

    if return_idx:
        return downsampled_xyz, downsampled_idx
    else:
        return downsampled_xyz


class AttrDict(dict):
  __getattr__ = dict.__getitem__
  __setattr__ = dict.__setitem__


def generate_healpix_grid(recursion_level: int=None, size: int=None) -> np.ndarray:
  """Generates an equivolumetric grid on SO(3) following Yershova et al. (2010).
  Uses a Healpix grid on the 2-sphere as a starting point and then tiles it
  along the 'tilt' direction 6*2**recursion_level times over 2pi.
  Args:
    recursion_level: An integer which determines the level of resolution of the
      grid.  The final number of points will be 72*8**recursion_level.  A
      recursion_level of 2 (4k points) was used for training and 5 (2.4M points)
      for evaluation.
    size: A number of rotations to be included in the grid.  The nearest grid
      size in log space is returned.
  Returns:
    (N, 3, 3) array of rotation matrices, where N=72*8**recursion_level.
  """
  import healpy as hp  # pylint: disable=g-import-not-at-top
  # from airobot.utils import common

  assert not(recursion_level is None and size is None)
  if size:
    recursion_level = max(int(np.round(np.log(size/72.)/np.log(8.))), 0)
  number_per_side = 2**recursion_level
  number_pix = hp.nside2npix(number_per_side)
  s2_points = hp.pix2vec(number_per_side, np.arange(number_pix))
  s2_points = np.stack([*s2_points], 1)

  # Take these points on the sphere and
  azimuths = np.arctan2(s2_points[:, 1], s2_points[:, 0])
  tilts = np.linspace(0, 2*np.pi, 6*2**recursion_level, endpoint=False)
  polars = np.arccos(s2_points[:, 2])
  grid_rots_mats = []
  for tilt in tilts:
    # Build up the rotations from Euler angles, zyz format
    # rot_mats = tfg.rotation_matrix_3d.from_euler(
    #     np.stack([azimuths,
    #               np.zeros(number_pix),
    #               np.zeros(number_pix)], 1))
    # rot_mats = rot_mats @ tfg.rotation_matrix_3d.from_euler(
    #     np.stack([np.zeros(number_pix),
    #               np.zeros(number_pix),
    #               polars], 1))
    # rot_mats = rot_mats @ tf.expand_dims(
    #     tfg.rotation_matrix_3d.from_euler([tilt, 0., 0.]), 0)

    euler = np.stack([azimuths, np.zeros(number_pix), np.zeros(number_pix)], 1)
    # rot_mats = common.euler2rot(euler)
    rot_mats = R.from_euler('xyz', euler).as_matrix()

    euler2 = np.stack([np.zeros(number_pix), np.zeros(number_pix), polars], 1)
    # rot_mats = rot_mats @ common.euler2rot(euler2)
    rot_mats = rot_mats @ R.from_euler('xyz', euler2).as_matrix()

    euler3 = [tilt, 0, 0]
    # rot_mats = rot_mats @ common.euler2rot(euler3)
    rot_mats = rot_mats @ R.from_euler('xyz', euler3).as_matrix()

    grid_rots_mats.append(rot_mats)

  grid_rots_mats = np.concatenate(grid_rots_mats, 0)
  return grid_rots_mats


def hasattr_and_true(o, st: str) -> bool:
    if hasattr(o, st):
        attr = getattr(o, st)
        if attr:
            return True
    return False