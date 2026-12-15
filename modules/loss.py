import torch
import torch.nn as nn

from modules.smpl import SMPL
from modules.geometry import axis_angle_to_rotation_matrix


def batch_pc_normalize(pc):
    pc -= pc.mean(1, True)
    return pc / pc.norm(dim=-1, keepdim=True).max(1, True)[0]


class Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion_param = nn.MSELoss()
        self.criterion_joints = nn.MSELoss()
        self.criterion_vertices = nn.MSELoss()
        self.smpl = SMPL()

    def forward(self, **kw):
        B = kw['human_points'].shape[0]

        gt_pose = kw['pose']  # (B, 72)

        gt_rotmats = axis_angle_to_rotation_matrix(
            gt_pose.reshape(-1, 3)).reshape(B, 24, 3, 3)

        gt_full_joints = kw['full_joints'].reshape(B, 24, 3)

        details = {}

        device = gt_pose.device
        dtype = gt_rotmats.dtype

        # Use neutral shape for predictions and targets, as in the evaluation metrics.
        zero_betas = torch.zeros((B, 10), device=device, dtype=dtype)

        gt_human_vertices = None

        if 'pred_rotmats' in kw:
            # L_{\theta}
            pred_rotmats = kw['pred_rotmats'].reshape(B, 24, 3, 3)
            loss_param = self.criterion_param(pred_rotmats, gt_rotmats)
            details['loss_param'] = loss_param

            # L_{J_{SMPL}} and L_{V_{SMPL}}
            # Predicted dense SMPL mesh from predicted rotations
            pred_human_vertices = self.smpl(pred_rotmats, zero_betas)  # (B, 6890, 3)

            # SMPL joint loss: supervise joints regressed from the predicted dense mesh
            pred_smpl_joints = self.smpl.get_full_joints(
                pred_human_vertices).reshape(B, 24, 3)

            loss_smpl_joints = self.criterion_joints(
                pred_smpl_joints, gt_full_joints)
            details['loss_smpl_joints'] = loss_smpl_joints

            # Dense SMPL vertex-level loss: supervise all 6890 SMPL vertices
            with torch.no_grad():
                gt_human_vertices = self.smpl(gt_rotmats, zero_betas)  # (B, 6890, 3)

            loss_smpl_vertices = self.criterion_vertices(
                pred_human_vertices, gt_human_vertices)
            details['loss_smpl_vertices'] = loss_smpl_vertices

        if 'pred_full_joints' in kw:
            # L_{J}
            pred_full_joints = kw['pred_full_joints']
            loss_full_joints = self.criterion_joints(
                pred_full_joints, gt_full_joints)
            details['loss_full_joints'] = loss_full_joints


        if 'pred_vertices_sub' in kw:
            pred_vertices_sub = kw['pred_vertices_sub']

            sample_indices = kw['vertex_sample_indices']

            if gt_human_vertices is None:
                with torch.no_grad():
                    gt_human_vertices = self.smpl(gt_rotmats, zero_betas)  # (B, 6890, 3)

            gt_vertices_sub = gt_human_vertices[:, sample_indices, :]

            loss_vertex = self.criterion_vertices(pred_vertices_sub, gt_vertices_sub)
            details['loss_vertex'] = loss_vertex


        loss = 0.0
        if 'loss_param' in details:
            loss += 1.0 * details['loss_param']

        if 'loss_smpl_joints' in details:
            loss += 5.0 * details['loss_smpl_joints']

        if 'loss_full_joints' in details:
            loss += 5.0 * details['loss_full_joints']

        if 'loss_vertex' in details:
            loss += 5.0 * details['loss_vertex']
        
        # Dense SMPL vertex-level loss for final SMPL mesh
        if 'loss_smpl_vertices' in details:
            loss += 5.0 * details['loss_smpl_vertices']

        details['loss'] = loss
        return loss, details
