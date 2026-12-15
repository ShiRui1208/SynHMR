import numpy as np
import torch
import h5py
from torch.utils.data import Dataset
import os
import random
from yacs.config import CfgNode


def pc_normalize(pc):
    pc[..., 0:2] -= np.mean(pc[..., 0:2], axis=0, keepdims=True)
    pc[..., 2] -= np.mean(pc[..., 2])
    pc /= 1.2
    return pc


def pc_normalize_w_raw_z(pc):
    pc[..., 0:2] -= np.mean(pc[..., 0:2], axis=0, keepdims=True)
    return pc


def augment(points, points_num):
    augmented_points = points.copy()

    scale = np.random.uniform(0.9, 1.1)
    augmented_points *= scale

    available = max(1, min(len(points), int(points_num)))
    dropout_ratio = np.clip(np.random.random() * (1 - 50 / available), 0, 0.5)
    drop_idx = np.where(np.random.random(len(points)) <= dropout_ratio)
    augmented_points[drop_idx] = augmented_points[0]

    jittered_points = np.clip(
        0.01 * np.random.randn(*augmented_points.shape), -0.05, 0.05)
    augmented_points += jittered_points

    return augmented_points


def affine(X, matrix):
    if type(X) == np.ndarray:
        res = np.concatenate((X, np.ones((*X.shape[:-1], 1))), axis=-1).T
        res = np.dot(matrix, res).T
    else:
        res = torch.cat((X, torch.ones((*X.shape[:-1], 1)).to(X.device)), axis=-1)
        res = matrix.to(X.device).matmul(res.transpose(1, 2)).transpose(1, 2)
    return res[..., :-1]


class SingleFrameDataset(Dataset):
    default_cfg = {
        'dataset_path': 'your_hdf5_dataset_path',
        'use_aug': False,
        'use_rot': False,
        'use_straight': False,
        'use_pc_w_raw_z': False,
        'ret_raw_pc': False,
        'seqlen': 1,
        'use_sample': False,
        'concat_info': False,
        'drop_first_n': 0,
        'add_noice_pc': False,
        'noice_pc_scale': 1.5,
        'set_body_label_all_one': False,
        'noice_pc_rate': 1.0,
        'replace_noice_pc': False,
        'replace_noice_pc_rate': 0.2,
        'random_permutation': False,
        'use_trans_to_normalize': False,
        'replace_pc_strategy': 'random',
        'noise_distribution': 'uniform'
    }


    def __init__(self, cfg=None, **kwargs):
        super().__init__()
        if cfg is not None:
            self.cfg = cfg
            self.cfg.update({k: v for k, v in SingleFrameDataset.default_cfg.items() if
                             k not in self.cfg})
        else:
            cfg = SingleFrameDataset.default_cfg.copy()
            cfg.update(kwargs)
            self.cfg = CfgNode(cfg)

        self.update_cfg()

    def update_cfg(self, **kwargs):
        assert all([k in self.cfg for k in kwargs.keys()])
        self.cfg.update(kwargs)

        self.dataset_path = self.cfg.dataset_path
        self.dataset_ids = self.cfg.dataset_ids

        if self.cfg.seqlen != 1:
            raise ValueError('SingleFrameDataset requires seqlen = 1')

        if not self.dataset_ids or isinstance(self.dataset_ids, str):
            raise ValueError('dataset_ids must be a non-empty list of dataset names')
        self.length = 0
        self.lidar_to_mocap_RT_flag = True
        self.close()
        point_count = None
        for dataset_id in self.dataset_ids:
            path = os.path.join(self.dataset_path, f'{dataset_id}.hdf5')
            with h5py.File(path, 'r') as f:
                frames = len(f['pose'])
                if not 0 <= self.cfg.drop_first_n < frames:
                    raise ValueError(f'{path}: no usable frames or invalid drop_first_n')
                points_key = 'masked_point_clouds' if 'masked_point_clouds' in f else 'point_clouds'
                if points_key not in f or f[points_key].ndim != 3 or f[points_key].shape[1] < 256:
                    raise ValueError(f'{path}: expected at least 256 points per frame')
                if point_count is not None and point_count != f[points_key].shape[1]:
                    raise ValueError(f'{path}: all files in one split must use the same number of points')
                point_count = f[points_key].shape[1]
                shapes = {'pose': (72,), 'shape': (10,), 'trans': (3,), 'points_num': (),
                          'full_joints': (24, 3), points_key: (point_count, 3)}
                for name, shape in shapes.items():
                    expected = (frames,) + shape
                    if name not in f or f[name].shape != expected:
                        raise ValueError(f'{path}: expected {name} with shape {expected}')
                self.length += frames - self.cfg.drop_first_n
                if 'lidar_to_mocap_RT' not in f:
                    self.lidar_to_mocap_RT_flag = False

        if self.cfg.use_rot or self.cfg.use_straight:
            from modules.smpl import SMPL
            self.smpl = SMPL()
        else:
            self.lidar_to_mocap_RT_flag = False

    def close(self):
        if hasattr(self, 'datas'):
            for data in self.datas:
                data.close()
            del self.datas

    def __del__(self):
        self.close()

    def open_hdf5(self):
        self.datas = []
        self.datas_length = []

        for id in self.dataset_ids:
            f = h5py.File(os.path.join(self.dataset_path, f'{id}.hdf5'), 'r')
            self.datas_length.append(len(f['pose']))
            self.datas.append(f)

    def access_hdf5(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        raw_index = int(index)
        for data, length in zip(self.datas, self.datas_length):
            dataset_max_index = (length - self.cfg.drop_first_n) - 1

            if index > dataset_max_index:
                index -= dataset_max_index + 1
            else:
                l = self.cfg.drop_first_n + index


                pose = data['pose'][l]
                betas = data['shape'][l]
                trans = data['trans'][l]

                if 'masked_point_clouds' in data:
                    human_points = data['masked_point_clouds'][l]
                else:
                    human_points = data['point_clouds'][l]

                points_num = data['points_num'][l]
                full_joints = data['full_joints'][l]

                rotmats = data['rotmats'][l] if 'rotmats' in data else None


                if self.lidar_to_mocap_RT_flag:
                    if 'lidar_to_mocap_RT' in data:
                        lidar_to_mocap_RT = data['lidar_to_mocap_RT'][l]
                    else:
                        assert self.cfg.use_rot is False, f'[ERROR]: data{data} dont have lidar_to_mocap_RT! use_rot option only support dataset has lidar_to_mocap_RT option.'
                        lidar_to_mocap_RT = None
                else:
                    lidar_to_mocap_RT = None


                body_label = data['body_label'][l] if 'body_label' in data else None

                back_pc = data['background_m'][l] if 'background_m' in data else None
                twice_noice = data['whole_noise'][l] if 'whole_noise' in data else None
                plane_model = data['plane_model'][l] if 'plane_model' in data else None

                sample_pc = data['sample_pc'][l] if 'sample_pc' in data else None
                boundary_label = data['boundary_label'][l] if 'boundary_label' in data else None
                project_image = data['project_image'][l] if 'project_image' in data else None

                return pose, betas, trans, human_points, points_num, full_joints, \
                    rotmats, lidar_to_mocap_RT, body_label, sample_pc, boundary_label \
                    , project_image, back_pc, plane_model, twice_noice

        raise IndexError(raw_index)

    def access_hdf5_dataset(self, dataset_id, dataset_key):
        if not hasattr(self, 'datas'):
            self.open_hdf5()
        return self.datas[self.dataset_ids.index(dataset_id)][dataset_key]

    def acquire_hdf5_by_index(self, index):
        if not hasattr(self, 'datas'):
            self.open_hdf5()
        if not 0 <= index < self.length:
            raise IndexError(index)
        for i, (data, length) in enumerate(zip(self.datas, self.datas_length)):
            usable = length - self.cfg.drop_first_n
            if index < usable:
                return i, data
            index -= usable

    def split_list_by_dataset(self, *l):
        left_i = 0
        for i, length in enumerate(self.datas_length):
            dataset_length = length - self.cfg.drop_first_n
            yield [self.dataset_ids[i], ] + [e[left_i:left_i + dataset_length] for e in
                                             l]
            left_i += dataset_length

        assert all([len(e) == left_i for e in l]), 'assert false:split_list_by_dataset'


    def get_range(self, initial, point, boundary, error_index):
        for i in error_index:
            if min(initial, boundary[i]) < point < max(initial, boundary[i]):
                return [initial - point, boundary[i] - point]
        return [0, 0]

    def add_dis_xy(self, P_x_, P_y_, boundary_x_, boundary_y_):
        error_x_index = np.argsort(np.abs(boundary_x_ - P_x_))
        intial = boundary_y_[error_x_index[0]]
        range_y = self.get_range(intial, P_y_, boundary_y_, error_x_index)
        random_dis = random.uniform(range_y[0], range_y[1])
        return P_y_ + random_dis


    def add_dis_z(self, P_x_, P_y_, P_z_, boundary_x_, boundary_y_, boundary_z_):
        error_x_index = np.argsort(
            ((boundary_x_ - P_x_) ** 2 + (boundary_y_ - P_y_) ** 2) ** 0.5)
        intial = boundary_z_[error_x_index[0]]
        range_y = self.get_range(intial, P_z_, boundary_z_, error_x_index)
        random_dis = random.uniform(range_y[0], range_y[1])
        return P_z_ + random_dis

    def __getitem__(self, index):
        if not hasattr(self, 'datas'):
            self.open_hdf5()

        item = {}
        item['index'] = index

        (pose, betas, trans, human_points, points_num, full_joints, rotmats,
         lidar_to_mocap_RT, body_label, sample_pc, boundary_label, project_image,
         back_pc, plane_model, twice_noise) = self.access_hdf5(index)

        if self.cfg.ret_raw_pc:
            item['point_clouds'] = human_points.copy()
        if self.cfg.use_sample:
            if sample_pc is None:
                raise ValueError('use_sample requires sample_pc in the HDF5 file')
            human_points = sample_pc

        count = len(human_points)
        if self.cfg.add_noice_pc:
            unique = np.unique(human_points, axis=0)
            extra = count - len(unique)
            noisy = int(extra * self.cfg.noice_pc_rate)
            repeated = unique[np.random.choice(len(unique), extra - noisy)]
            noise = (np.random.rand(noisy, 3) - 0.5) * self.cfg.noice_pc_scale
            human_points = np.concatenate((unique, repeated, noise + unique.mean(axis=0)))
            body_label = np.arange(count) < count - noisy

        if self.cfg.set_body_label_all_one or body_label is None:
            body_label = np.ones(count)
        if self.cfg.use_trans_to_normalize:
            points = human_points - trans
            if back_pc is not None:
                back_pc = back_pc - trans
            if twice_noise is not None:
                twice_noise = twice_noise - trans
        elif self.cfg.use_pc_w_raw_z:
            points = pc_normalize_w_raw_z(human_points.copy())
        else:
            points = pc_normalize(human_points.copy())

        rate = self.cfg.replace_noice_pc_rate
        if self.cfg.replace_noice_pc and rate > 0:
            center = np.array([0, -0.23081176, 0])
            strategy = self.cfg.replace_pc_strategy
            if strategy == 'random':
                mask = np.random.choice(count, int(count * rate), replace=False)
            elif strategy in ('ballquery1', 'ballquery16'):
                center = points[np.random.randint(count)]
                mask = np.linalg.norm(points - center, axis=-1) < rate
            else:
                raise ValueError(f'Unknown point replacement strategy: {strategy}')
            if self.cfg.noise_distribution == 'uniform':
                noise = (np.random.rand(count, 3) - 0.5) * [0.8, 0.8, 1.2] + [0, -0.23081176, 0]
            elif self.cfg.noise_distribution == 'normal':
                noise = np.random.randn(count, 3) * rate + center
            else:
                raise ValueError('Unknown noise distribution')
            points[mask] = noise[mask]
            body_label[mask] = 0

        if self.cfg.random_permutation:
            order = np.random.permutation(count)
            points = points[order]
            body_label = body_label[order]
        if self.cfg.use_aug:
            points = augment(points, points_num)

        item['human_points'] = torch.as_tensor(points, dtype=torch.float32)
        item['points_num'] = torch.as_tensor(points_num, dtype=torch.int32)
        item['body_label'] = torch.as_tensor(body_label, dtype=torch.float64)
        for key, value in [('pose', pose), ('betas', betas), ('trans', trans),
                           ('full_joints', full_joints), ('rotmats', rotmats),
                           ('lidar_to_mocap_RT', lidar_to_mocap_RT), ('back_pc', back_pc),
                           ('twice_noise', twice_noise), ('plane_model', plane_model)]:
            if value is not None:
                item[key] = torch.as_tensor(value, dtype=torch.float32)

        if self.cfg.concat_info:
            if back_pc is None or boundary_label is None or boundary_label.shape != points.shape:
                raise ValueError('concat_info requires background and boundary point coordinates')
            boundary = boundary_label - trans if self.cfg.use_trans_to_normalize else boundary_label
            item['human_points'] = torch.cat(
                (item['human_points'], item['back_pc'], torch.as_tensor(boundary).float()), dim=0)

        return item

    def __len__(self):
        return self.length


def collate(batch, _use_shared_memory=True):
    """Stack frames without silently dropping invalid samples."""
    if not batch or any(item is None for item in batch):
        raise ValueError('Empty or invalid sample in batch')

    import re
    error_msg = "batch must contain tensors, numbers, dicts or lists; found {}"
    elem_type = type(batch[0])
    if isinstance(batch[0], torch.Tensor):
        out = None
        if _use_shared_memory:
            # If we're in a background process, concatenate directly into a
            # shared memory tensor to avoid an extra copy
            numel = sum([x.numel() for x in batch])
            storage = batch[0].storage()._new_shared(numel)
            out = batch[0].new(storage)
        return torch.stack(batch, 0, out=out)
    elif elem_type.__module__ == 'numpy' and elem_type.__name__ != 'str_' \
            and elem_type.__name__ != 'string_':
        elem = batch[0]
        assert elem_type.__name__ == 'ndarray'
        # array of string classes and object
        if re.search('[SaUO]', elem.dtype.str) is not None:
            raise TypeError(error_msg.format(elem.dtype))
        batch = [torch.from_numpy(b) for b in batch]
        try:
            return torch.stack(batch, 0)
        except RuntimeError:
            return batch
    elif batch[0] is None:
        return list(batch)
    elif isinstance(batch[0], int):
        return torch.LongTensor(batch)
    elif isinstance(batch[0], float):
        return torch.DoubleTensor(batch)
    elif isinstance(batch[0], str):
        return batch
    elif isinstance(batch[0], dict):
        return {key: collate([d[key] for d in batch]) for key in batch[0]}
    elif isinstance(batch[0], (tuple, list)):
        transposed = zip(*batch)
        return [collate(samples) for samples in transposed]

    raise TypeError((error_msg.format(type(batch[0]))))
