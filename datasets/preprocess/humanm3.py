import os
import argparse
import json
import numpy as np
import h5py
import torch
import sys
from plyfile import PlyData
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from modules.smpl import SMPL

DATASET_ROOT = 'data/humanm3'
OUTPUT_DIR = 'hdf5_file/humanm3'
SCENES = ['basketball1', 'basketball2', 'intersection', 'plaza']
NUM_POINTS = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def read_ply(filename):
    try:
        with open(filename, 'rb') as f:
            plydata = PlyData.read(f)
        data = plydata['vertex'].data
        points = np.vstack([data['x'], data['y'], data['z']]).T
        return points.astype(np.float64)
    except Exception as e:
        return np.zeros((0, 3), dtype=np.float64)


def fix_points_num(points: np.array, num_points: int):
    points = points[~np.isnan(points).any(axis=-1)]

    points = points[~np.isinf(points).any(axis=-1)]

    origin_num_points = points.shape[0]

    if origin_num_points < 10:
        return np.zeros((0, 3), dtype=np.float64)

    if origin_num_points < num_points:
        num_whole_repeat = num_points // origin_num_points
        res = points.repeat(num_whole_repeat, axis=0)
        num_remain = num_points % origin_num_points
        res = np.vstack((res, res[:num_remain]))
    else:
        res = points[np.random.choice(origin_num_points, num_points, replace=False)]
    return res


def parse_humanm3_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    beta = np.array(data['betas'], dtype=np.float64)
    trans = np.array(data['transl'], dtype=np.float64)
    global_orient = np.array(data['global_orient'], dtype=np.float64)
    body_pose = np.array(data['body_pose'], dtype=np.float64)

    hand_pose = np.zeros((6,), dtype=np.float64)
    pose = np.concatenate([global_orient, body_pose, hand_pose], axis=0)

    return beta, pose, trans


def has_nan_or_inf(arr):
    return np.isnan(arr).any() or np.isinf(arr).any()


def process_split(split_name, dataset_root, output_dir, smpl):
    print(f"\nProcessing split: {split_name} ...")
    split_root = os.path.join(dataset_root, split_name)

    if not os.path.isdir(split_root):
        print(f"Skipping missing split: {split_root}")
        return

    all_poses = []
    all_betas = []
    all_trans = []
    all_pcd = []
    all_points_nums = []

    total_files = 0
    valid_files = 0
    skipped_files = 0

    for scene in SCENES:
        scene_path = os.path.join(split_root, scene)
        if not os.path.exists(scene_path): continue

        sub_dirs = []
        if scene == 'basketball1':
            if os.path.exists(os.path.join(scene_path, 'split1')): sub_dirs.append('split1')
            if os.path.exists(os.path.join(scene_path, 'split2')): sub_dirs.append('split2')
        else:
            sub_dirs.append('.')

        for sub in sub_dirs:
            curr_path = os.path.join(scene_path, sub)
            pcd_dir = os.path.join(curr_path, 'point_clouds')
            smpl_dir = os.path.join(curr_path, 'smpl')

            if not (os.path.exists(pcd_dir) and os.path.exists(smpl_dir)): continue

            ply_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith('.ply')])
            print(f"  Scanning {scene}/{sub}: {len(ply_files)} files")

            for ply_file in tqdm(ply_files, desc=f"{scene}/{sub}"):
                total_files += 1
                base_name = os.path.splitext(ply_file)[0]
                json_file = base_name + '.json'
                ply_path = os.path.join(pcd_dir, ply_file)
                json_path = os.path.join(smpl_dir, json_file)

                if not os.path.exists(json_path):
                    skipped_files += 1
                    continue

                try:
                    points_raw = read_ply(ply_path)

                    points_fixed = fix_points_num(points_raw, NUM_POINTS)

                    if points_fixed.shape[0] < NUM_POINTS:
                        skipped_files += 1
                        continue

                    if has_nan_or_inf(points_fixed):
                        skipped_files += 1
                        continue

                    beta, pose, trans = parse_humanm3_json(json_path)

                    if has_nan_or_inf(beta) or has_nan_or_inf(pose) or has_nan_or_inf(trans):
                        skipped_files += 1
                        continue

                    points_num = min(NUM_POINTS, points_raw.shape[0])
                    if points_num < 50:
                        skipped_files += 1
                        continue

                    all_poses.append(pose)
                    all_betas.append(beta)
                    all_trans.append(trans)
                    all_pcd.append(points_fixed)
                    all_points_nums.append(points_num)

                    valid_files += 1

                except Exception as e:
                    skipped_files += 1
                    continue

    print(f"Split {split_name} Summary: Total={total_files}, Valid={valid_files}, Skipped={skipped_files}")

    if len(all_poses) == 0:
        print(f"No valid data for {split_name}!")
        return

    np_poses = np.stack(all_poses).astype(np.float64)
    np_betas = np.stack(all_betas).astype(np.float64)
    np_trans = np.stack(all_trans).astype(np.float64)
    np_pcd = np.stack(all_pcd).astype(np.float64)
    np_nums = np.array(all_points_nums).astype(np.float64)

    print(f"Computing SMPL joints on {device}...")
    batch_size = 128
    num_samples = np_poses.shape[0]

    t_poses = torch.from_numpy(np_poses).float().to(device)
    t_betas_zero = torch.zeros((num_samples, 10)).float().to(device)

    full_joints_list = []

    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_pose = t_poses[i: i + batch_size]
            batch_beta = t_betas_zero[i: i + batch_size]

            verts = smpl(batch_pose, batch_beta)
            joints = smpl.get_full_joints(verts)

            full_joints_list.append(joints.cpu().numpy())

    np_full_joints = np.concatenate(full_joints_list, axis=0).astype(np.float64)

    out_filename = f"humanm3_{split_name}.hdf5"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, out_filename)

    print(f"Saving to {out_path} ...")
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('pose', data=np_poses)
        f.create_dataset('shape', data=np_betas)
        f.create_dataset('trans', data=np_trans)
        f.create_dataset('point_clouds', data=np_pcd)
        f.create_dataset('points_num', data=np_nums)
        f.create_dataset('full_joints', data=np_full_joints)
        f.create_dataset('depth', data=[])

    print(f"Done! {split_name} saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', default=DATASET_ROOT, help='Directory containing train/ and test/')
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    args = parser.parse_args()
    if not os.path.isdir(args.dataset_root):
        parser.error(f'Dataset directory not found: {args.dataset_root}')
    smpl = SMPL().to(device)
    for split in ('train', 'test'):
        process_split(split, args.dataset_root, args.output_dir, smpl)


if __name__ == "__main__":
    main()
