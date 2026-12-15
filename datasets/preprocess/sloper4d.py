import numpy as np
import pickle
import h5py
import torch
import os
import sys
import argparse
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from modules.smpl import SMPL

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def fix_points_num(points: np.array, num_points: int):
    points = points[np.isfinite(points).all(axis=-1)]
    if not len(points):
        raise ValueError('Cannot sample an empty point cloud')

    origin_num_points = points.shape[0]

    if origin_num_points < num_points:
        num_whole_repeat = num_points // origin_num_points
        res = points.repeat(num_whole_repeat, axis=0)
        num_remain = num_points % origin_num_points
        res = np.vstack((res, res[:num_remain]))

    if origin_num_points >= num_points:
        res = points[np.random.choice(origin_num_points, num_points)]

    return res


def process_sloper4d_pkl(pkl_path, output_path, target_npoints=512):
    print(f"Processing {pkl_path}...")

    with open(pkl_path, 'rb') as f:
        data_list = pickle.load(f)

    if not data_list:
        raise ValueError(f'No frames in {pkl_path}')
    smpl = SMPL().to(device)
    whole_poses = []
    whole_shapes = []
    whole_trans = []
    whole_point_clouds = []
    whole_points_nums = []
    whole_full_joints = []


    print(f"Parsing {len(data_list)} frames and processing point clouds...")

    for frame in tqdm(data_list):
        pose = frame['pose'].astype(np.float64)
        beta = frame['beta'].astype(np.float64)
        trans = frame['trans'].astype(np.float64)
        pc = frame['point_clouds'].astype(np.float64)

        original_num = pc.shape[0]
        fixed_pc = fix_points_num(pc, target_npoints)

        whole_poses.append(pose)
        whole_shapes.append(beta)
        whole_trans.append(trans)
        whole_point_clouds.append(fixed_pc)
        whole_points_nums.append(original_num)

    whole_poses = np.stack(whole_poses)  # (N, 72)
    whole_shapes = np.stack(whole_shapes)  # (N, 10)
    whole_trans = np.stack(whole_trans)  # (N, 3)
    whole_point_clouds = np.stack(whole_point_clouds)  # (N, target_npoints, 3)
    whole_points_nums = np.array(whole_points_nums).astype(np.float64)  # (N, )

    print("Computing SMPL joint positions with all shape parameters set to zero...")

    poses_tensor = torch.from_numpy(whole_poses).float().to(device)
    n_samples = len(whole_poses)

    batch_size = 128
    all_joints_list = []

    with torch.no_grad():
        for i in tqdm(range(0, n_samples, batch_size)):
            batch_pose = poses_tensor[i: i + batch_size]
            curr_batch_size = batch_pose.shape[0]

            batch_beta_zeros = torch.zeros((curr_batch_size, 10)).to(device)

            batch_vertices = smpl(batch_pose, batch_beta_zeros)

            joints = smpl.get_full_joints(batch_vertices)


            all_joints_list.append(joints.cpu().numpy())

    whole_full_joints = np.concatenate(all_joints_list, axis=0).astype(np.float64) # (N, 24, 3)

    print(f"Writing HDF5 data to {output_path}...")

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('pose', data=whole_poses)
        f.create_dataset('shape', data=whole_shapes)
        f.create_dataset('trans', data=whole_trans)
        f.create_dataset('point_clouds', data=whole_point_clouds)
        f.create_dataset('points_num', data=whole_points_nums)
        f.create_dataset('full_joints', data=whole_full_joints)

        f.create_dataset('depth', data=[])

    print("Conversion complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl_dir', type=str, required=True, help='Directory containing the SLOPER4D train.pkl and test.pkl files')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory for the output HDF5 files')
    args = parser.parse_args()

    train_pkl = os.path.join(args.pkl_dir, 'train.pkl')
    if os.path.exists(train_pkl):
        output_h5 = os.path.join(args.output_dir, 'sloper4d_train.hdf5')
        process_sloper4d_pkl(train_pkl, output_h5)
    else:
        print(f"File {train_pkl} not found. Skipping the training set.")

    test_pkl = os.path.join(args.pkl_dir, 'test.pkl')
    if os.path.exists(test_pkl):
        output_h5 = os.path.join(args.output_dir, 'sloper4d_test.hdf5')
        process_sloper4d_pkl(test_pkl, output_h5)
    else:
        print(f"File {test_pkl} not found. Skipping the test set.")
