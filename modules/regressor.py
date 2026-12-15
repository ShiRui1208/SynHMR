from modules.geometry import rot6d_to_rotmat
from modules.gcn import JointGCN
from modules.transformer_decoder import TransformerDecoder
from pointnet2_ops.pointnet2_modules import PointnetSAModule
from typing import Optional, Tuple

import torch
import torch.nn as nn
from pointnet2_ops.pointnet2_utils import furthest_point_sample
from modules.smpl import SMPL


class PointNet2Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.SA_modules = nn.ModuleList()

        # Level 1: N input points (default 512) -> 256 points (Feature dim: 128)
        self.SA_modules.append(
            PointnetSAModule(
                npoint=256,
                radius=0.2,
                nsample=32,
                mlp=[0, 64, 64, 128],
                use_xyz=True,
            )
        )

        # Level 2: 256 -> 128 points (Feature dim: 256)
        self.SA_modules.append(
            PointnetSAModule(
                npoint=128,
                radius=0.4,
                nsample=32,
                mlp=[128, 128, 128, 256],
                use_xyz=True,
            )
        )

        # Level 3: 128 -> 64 points (Feature dim: 512)
        self.SA_modules.append(
            PointnetSAModule(
                npoint=64,
                radius=0.8,
                nsample=32,
                mlp=[256, 256, 256, 512],
                use_xyz=True,
            )
        )

        # Level 4: Global Feature (Feature dim: 1024)
        self.SA_modules.append(
            PointnetSAModule(
                mlp=[512, 512, 512, 1024], use_xyz=True
            )
        )

    def _break_up_pc(self, pc: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xyz = pc[..., :3].contiguous()
        features = pc[..., 3:].transpose(
            1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def forward(self, data):
        x = data['human_points']  # (B, N, 3)
        xyz, features = self._break_up_pc(x)

        l1_xyz, l1_features = self.SA_modules[0](xyz, features)
        l2_xyz, l2_features = self.SA_modules[1](l1_xyz, l1_features)
        l3_xyz, l3_features = self.SA_modules[2](l2_xyz, l2_features)
        _, features_global = self.SA_modules[3](l3_xyz, l3_features)
        global_feat = features_global.squeeze(-1)  # (B, 1024)
        return global_feat, l1_features, l1_xyz, l2_features, l2_xyz, l3_features, l3_xyz


class MLP(nn.Module):
    def __init__(self, n_input, n_output, n_hidden, n_layer=2):
        super(MLP, self).__init__()

        layers = []
        layers.append(nn.Linear(n_input, n_hidden))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout())

        for _ in range(n_layer - 1):
            layers.append(nn.Linear(n_hidden, n_hidden))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout())

        layers.append(nn.Linear(n_hidden, n_output))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Regressor(nn.Module):
    def __init__(self, num_layers=6, num_vertices=256):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be positive')
        if not 1 <= num_vertices <= 6890:
            raise ValueError('num_vertices must be between 1 and 6890')
        self.num_vertices = num_vertices

        self.num_noise_sample = 3
        self.num_noisy_joints = 4
        self.noise_sigma = 0.2

        # PointNet++ encodes each point cloud independently.
        self.encoder = PointNet2Encoder()

        # Predict 24 joints and the configured number of SMPL vertices.
        self.pose_s1 = MLP(1024, 24 * 3, 1024)

        self.pose_s1_verts = MLP(1024, self.num_vertices * 3, 1024)

        self.d_model = 256

        self.l1_proj = nn.Conv1d(128, self.d_model, kernel_size=1)

        self.l3_proj = nn.Conv1d(512, self.d_model, kernel_size=1)

        self.transformer = TransformerDecoder(
            num_layers=num_layers,
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=1024,
            dropout=0.1
        )

        self.joint_embedding = nn.Embedding(24, self.d_model)

        self.vertex_embedding = nn.Embedding(self.num_vertices, self.d_model)
        self._init_tpose_indices()
        self.pose_s2 = JointGCN(3 + self.d_model + 1024)

    def _init_tpose_indices(self):
        temp_smpl = SMPL().cuda()

        t_pose = torch.zeros((1, 72)).cuda()
        t_beta = torch.zeros((1, 10)).cuda()

        with torch.no_grad():
            t_verts = temp_smpl(t_pose, t_beta).contiguous() # (1, 6890, 3)
            indices = furthest_point_sample(t_verts, self.num_vertices)

        self.register_buffer('sample_indices', indices.squeeze(0).long())

        print(f"Sampled {self.num_vertices} SMPL template vertices with FPS.")


    def generate_noisy_queries(self, coarse_joints):
        B, N, C = coarse_joints.shape
        device = coarse_joints.device

        # (B, 24, 3) -> (B, num_noise_sample, 24, 3)
        noisy_joints = coarse_joints.unsqueeze(1).repeat(1, self.num_noise_sample, 1, 1).clone()

        # (B, num_noise_sample, num_noisy_joints, 3)
        noise = torch.randn(B, self.num_noise_sample, self.num_noisy_joints, 3, device=device) * self.noise_sigma

        rand_indices = torch.rand(B, self.num_noise_sample, N, device=device).topk(self.num_noisy_joints, dim=2).indices

        rand_indices = rand_indices.unsqueeze(-1).repeat(1, 1, 1, 3)

        selected_joints = torch.gather(noisy_joints, 2, rand_indices)

        selected_joints += noise

        noisy_joints = noisy_joints.scatter(2, rand_indices, selected_joints)

        # Group by noise draw so each block follows the original batch order.
        return noisy_joints.transpose(0, 1).reshape(-1, N, C)


    def forward(self, data):
        pred = data.copy()

        # ===========================
        # Step 1: Extract global and local features with PointNet++
        # ===========================
        global_feat, l1_feats, l1_xyz, l2_feats, l2_xyz, l3_feats, l3_xyz = self.encoder(data)
        B = global_feat.shape[0]

        # ===========================
        # Step 2: Combine the three feature levels for cross-attention
        # ===========================
        # l1_feats: (B, 128, 256) -> proj -> (B, 256, 256)
        l1_feats_proj = self.l1_proj(l1_feats)

        l3_feats_proj = self.l3_proj(l3_feats)

        l1_feats_trans = l1_feats_proj.transpose(1, 2)  # (B, 256, 256)
        l2_feats_trans = l2_feats.transpose(1, 2)  # (B, 128, 256)
        l3_feats_trans = l3_feats_proj.transpose(1, 2)  # (B, 64, 256)

        # 256 + 128 + 64 points, each with 256 feature channels.
        multi_level_feats = torch.cat([l1_feats_trans, l2_feats_trans, l3_feats_trans], dim=1)

        # Coordinates follow the same point order: (B, 448, 3).
        multi_level_coords = torch.cat([l1_xyz, l2_xyz, l3_xyz], dim=1)

        # ===========================
        # Step 3: Predict initial joint and vertex coordinates
        # ===========================
        coarse_joints_flat = self.pose_s1(global_feat)  # (B, 72)
        coarse_joints = coarse_joints_flat.reshape(B, 24, 3)  # (B, 24, 3)

        coarse_verts = self.pose_s1_verts(global_feat).reshape(B, self.num_vertices, 3)

        # The clean batch comes first, followed by one batch per noise draw.
        if self.training:
            copies = self.num_noise_sample + 1
            noisy_joints = self.generate_noisy_queries(coarse_joints)
            coarse_joints = torch.cat([coarse_joints, noisy_joints], dim=0)
            coarse_verts = coarse_verts.repeat(copies, 1, 1)
            multi_level_feats = multi_level_feats.repeat(copies, 1, 1)
            multi_level_coords = multi_level_coords.repeat(copies, 1, 1)
            global_feat = global_feat.repeat(copies, 1)
            for key, value in data.items():
                if torch.is_tensor(value) and value.ndim and value.size(0) == B:
                    pred[key] = value.repeat(copies, *([1] * (value.ndim - 1)))

        current_B = coarse_joints.size(0)

        # ===========================
        # Step 4: Refine joint and vertex queries with the transformer
        # ===========================
        # Joint queries precede the sampled SMPL vertex queries.
        joint_embeds = self.joint_embedding.weight.expand(current_B, -1, -1)
        vert_embeds = self.vertex_embedding.weight.expand(current_B, -1, -1)
        tgt_embeds = torch.cat([joint_embeds, vert_embeds], dim=1)
        query_pos = torch.cat([coarse_joints, coarse_verts], dim=1)

        refined_output, transformer_feat = self.transformer(
            tgt=tgt_embeds,
            coarse_joints=query_pos,
            src_feats=multi_level_feats,
            src_coords=multi_level_coords
        )

        refined_joints = refined_output[:, :24, :]
        refined_vertices = refined_output[:, 24:, :]

        # ===========================
        # Step 5: Regress 6D joint rotations with the single-frame GCN
        # ===========================
        global_features = global_feat[:, None, :].expand(-1, 24, -1)
        joint_features = torch.cat(
            (refined_joints, transformer_feat[:, :24, :], global_features), dim=-1)
        rot6ds = self.pose_s2(joint_features)

        # ===========================
        # Step 6: Convert 6D rotations to matrices and assemble predictions
        # ===========================
        rotmats = rot6d_to_rotmat(rot6ds.reshape(-1, 6))
        pred['pred_rotmats'] = rotmats.reshape(current_B, 24, 3, 3)
        pred['pred_full_joints'] = refined_joints

        pred['pred_vertices_sub'] = refined_vertices
        pred['vertex_sample_indices'] = self.sample_indices

        return pred
