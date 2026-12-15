from plyfile import PlyData, PlyElement
import argparse
import numpy as np
import json
import os
import re
import sys
import h5py
import torch

sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from tools import multiprocess
from modules.smpl import SMPL

ROOT_PATH = 'data/lidarh26m'
MAX_PROCESS_COUNT = 64


def read_ply(filename):

    ply_data = PlyData.read(filename)['vertex'].data
    points = np.column_stack([ply_data[axis] for axis in ('x', 'y', 'z')])
    return points


def save_ply(filename, points):
    points = [(points[i, 0], points[i, 1], points[i, 2])
              for i in range(points.shape[0])]
    vertex = np.array(points, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    el = PlyElement.describe(vertex, 'vertex', comments=['vertices'])
    PlyData([el], text=False).write(filename)


def get_index(filename):
    basename = os.path.basename(filename)
    return int(os.path.splitext(basename)[0])


def get_sorted_filenames_by_index(dirname, isabs=True):
    if not os.path.exists(dirname):
        return []
    filenames = sorted((f for f in os.listdir(dirname)
                        if os.path.splitext(f)[0].isdigit()), key=get_index)
    if isabs:
        filenames = [os.path.join(dirname, filename) for filename in filenames]
    return filenames


def parse_json(json_filename):
    with open(json_filename) as f:
        content = json.load(f)
        beta = np.array(content['beta'], dtype=np.float32)
        pose = np.array(content['pose'], dtype=np.float32)
        trans = np.array(content['trans'], dtype=np.float32)
    return beta, pose, trans


def fix_points_num(points: np.array, num_points: int):
    points = points[np.isfinite(points).all(axis=-1)]
    origin_num_points = len(points)
    if not origin_num_points:
        raise ValueError('Cannot sample an empty point cloud')
    if origin_num_points < num_points:
        num_whole_repeat = num_points // origin_num_points
        res = points.repeat(num_whole_repeat, axis=0)
        num_remain = num_points % origin_num_points
        res = np.vstack((res, res[:num_remain]))
    if origin_num_points >= num_points:
        res = points[np.random.choice(origin_num_points, num_points)]
    return res


def read_capture(id, args, smpl, device):
    root = os.path.join(args.dataset_root, 'labels', '3d')
    def files(folder, suffix):
        paths = get_sorted_filenames_by_index(os.path.join(root, folder, str(id)))
        return [path for path in paths if path.lower().endswith(suffix)]

    # Pair by numeric frame ID, so a missing file cannot shift the target poses.
    json_filenames = files('pose', '.json')
    segment_filenames = files('segment', '.ply')
    pose_ids = [get_index(path) for path in json_filenames]
    cloud_ids = [get_index(path) for path in segment_filenames]
    if not pose_ids or pose_ids != cloud_ids or len(set(pose_ids)) != len(pose_ids):
        raise ValueError(f'Capture {id} requires matching, unique pose and point cloud IDs')
    workers = min(len(pose_ids), MAX_PROCESS_COUNT)
    cur_betas, cur_poses, cur_trans = multiprocess.multi_func(
        parse_json, workers, len(pose_ids), 'Load JSON files', True, json_filenames)
    cur_depths = get_sorted_filenames_by_index(os.path.join(root, 'depth', str(id)))
    cur_point_clouds = multiprocess.multi_func(
        read_ply, workers, len(pose_ids), 'Load point clouds', False, segment_filenames)

    cur_points_nums = [min(args.npoints, points.shape[0])
                       for points in cur_point_clouds]
    cur_point_clouds = [fix_points_num(
        points, args.npoints) for points in cur_point_clouds]


    poses = np.stack(cur_poses) # (N,72)
    betas = np.stack(cur_betas) # (N,10)
    trans = np.stack(cur_trans) # (N,3)
    point_clouds = np.stack(cur_point_clouds)
    points_nums = np.stack(cur_points_nums)
    depths = cur_depths

    with torch.no_grad():
        poses_tensor = torch.from_numpy(poses).to(device)
        joints = []
        for batch in poses_tensor.split(128):
            vertices = smpl(batch, batch.new_zeros(len(batch), 10))
            joints.append(smpl.get_full_joints(vertices).cpu().numpy())
    full_joints = np.concatenate(joints)
    return poses, betas, trans, point_clouds, points_nums, depths, full_joints


def get_sorted_ids(s):
    if re.fullmatch(r'[1-9]\d*-[1-9]\d*', s):
        first, last = map(int, s.split('-'))
        if first <= last:
            return list(range(first, last + 1))
    elif re.fullmatch(r'[1-9]\d*(,[1-9]\d*)*', s):
        return sorted(map(int, s.split(',')))
    raise ValueError('Use positive capture IDs such as 1,3,5 or 1-5')


def dump(args):
    ids = get_sorted_ids(args.ids)
    if args.npoints < 256:
        raise ValueError('PointNet++ requires at least 256 input points')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    smpl = SMPL().to(device)
    whole_poses = np.zeros((0, 72))
    whole_betas = np.zeros((0, 10))
    whole_trans = np.zeros((0, 3))
    whole_point_clouds = np.zeros((0, args.npoints, 3))
    whole_points_nums = np.zeros((0,))
    whole_full_joints = np.zeros((0, 24, 3))
    whole_depths = []

    for id in ids:
        poses, betas, trans, point_clouds, points_nums, depths, full_joints = read_capture(
            id, args, smpl, device)

        whole_poses = np.concatenate((whole_poses, poses))
        whole_betas = np.concatenate((whole_betas, betas))
        whole_trans = np.concatenate((whole_trans, trans))
        whole_point_clouds = np.concatenate(
            (whole_point_clouds, point_clouds))
        whole_points_nums = np.concatenate(
            (whole_points_nums, points_nums))
        whole_depths += depths
        whole_full_joints = np.concatenate(
            (whole_full_joints, full_joints))

    os.makedirs(args.output_dir, exist_ok=True)
    whole_filename = args.name if args.name.endswith('.hdf5') else args.name + '.hdf5'
    with h5py.File(os.path.join(args.output_dir, whole_filename), 'w') as f:
        f.create_dataset('pose', data=whole_poses)
        f.create_dataset('shape', data=whole_betas)
        f.create_dataset('trans', data=whole_trans)
        f.create_dataset('point_clouds', data=whole_point_clouds)
        f.create_dataset('points_num', data=whole_points_nums)
        f.create_dataset('depth', data=whole_depths)
        f.create_dataset('full_joints', data=whole_full_joints)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    subparser = parser.add_subparsers(required=True)
    parser_dump = subparser.add_parser('dump')
    parser_dump.add_argument('--dataset_root', default=ROOT_PATH, help='Directory containing labels/3d')
    parser_dump.add_argument('--output_dir', default='hdf5_file/lidarh26m')
    parser_dump.add_argument('--npoints', type=int, default=512)
    parser_dump.add_argument('--ids', type=str, required=True)
    parser_dump.add_argument('--name', type=str, required=True)
    parser_dump.set_defaults(func=dump)

    args = parser.parse_args()
    args.func(args)
