from modules.smpl import SMPL
import numpy as np
import torch


def compute_similarity_transform(S1, S2):
    """Align source points to target points using a similarity transform."""
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.T
        S2 = S2.T
        transposed = True
    assert(S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=1, keepdims=True)
    mu2 = S2.mean(axis=1, keepdims=True)
    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = np.sum(X1**2)

    # 3. Compute the cross-covariance matrix.
    K = X1.dot(X2.T)

    # 4. Compute the proper rotation R = V Z U^T.
    U, s, Vh = np.linalg.svd(K)
    V = Vh.T
    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = np.eye(U.shape[0])
    Z[-1, -1] *= np.sign(np.linalg.det(U.dot(V.T)))
    # Construct R.
    R = V.dot(Z.dot(U.T))

    # 5. Recover scale.
    scale = np.trace(R.dot(K)) / var1

    # 6. Recover translation.
    t = mu2 - scale * (R.dot(mu1))

    # 7. Transform the source points.
    S1_hat = scale * R.dot(S1) + t

    if transposed:
        S1_hat = S1_hat.T

    return S1_hat


def compute_similarity_transform_torch(S1, S2):
    """Align source points to target points using a similarity transform."""
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.T
        S2 = S2.T
        transposed = True
    assert (S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=1, keepdims=True)
    mu2 = S2.mean(axis=1, keepdims=True)
    X1 = S1 - mu1
    X2 = S2 - mu2


    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1 ** 2)


    # 3. Compute the cross-covariance matrix.
    K = X1.mm(X2.T)

    # 4. Compute the proper rotation R = V Z U^T.
    U, s, V = torch.svd(K)
    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[0], device=S1.device)
    Z[-1, -1] *= torch.sign(torch.det(U @ V.T))
    # Construct R.
    R = V.mm(Z.mm(U.T))


    # 5. Recover scale.
    scale = torch.trace(R.mm(K)) / var1
    # 6. Recover translation.
    t = mu2 - scale * (R.mm(mu1))

    # 7. Transform the source points.
    S1_hat = scale * R.mm(S1) + t

    if transposed:
        S1_hat = S1_hat.T

    return S1_hat


def batch_compute_similarity_transform_torch(S1, S2):
    """Align source points to target points using a similarity transform."""
    transposed = False
    if S1.shape[1] not in (2, 3):
        S1 = S1.permute(0, 2, 1)
        S2 = S2.permute(0, 2, 1)
        transposed = True
    assert(S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)

    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # 3. Compute the cross-covariance matrix.
    K = X1.bmm(X2.permute(0, 2, 1))

    # 4. Compute the proper rotation R = V Z U^T.
    U, s, V = torch.svd(K)

    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0], 1, 1)
    Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))

    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0, 2, 1)))

    # 5. Recover scale.
    scale = R.bmm(K).diagonal(dim1=1, dim2=2).sum(1) / var1

    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # 7. Transform the source points.
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0, 2, 1)

    return S1_hat


def align_by_pelvis(joints):
    """Center a single SMPL skeleton on the pelvis (joint 0)."""
    pelvis = joints[0, :]
    return joints - np.expand_dims(pelvis, axis=0)


def compute_errors(gt3ds, preds):
    """
    Gets MPJPE after pelvis alignment + MPJPE after Procrustes.
    Evaluates on the 24 common joints.
    Inputs:
      - gt3ds: N x 24 x 3
      - preds: N x 24 x 3
    """
    gt3ds = gt3ds - gt3ds[:, :1, :]
    preds = preds - preds[:, :1, :]
    errors = np.sqrt(((preds - gt3ds) ** 2).sum(-1)).mean(-1)
    S1_hat = batch_compute_similarity_transform_torch(
        torch.from_numpy(preds).float(), torch.from_numpy(gt3ds).float()).numpy()
    errors_pa = np.sqrt(((S1_hat - gt3ds) ** 2).sum(-1)).mean(-1)
    return errors, errors_pa


def compute_error_verts(pred_verts, target_verts):
    """Return mean Euclidean vertex error for each mesh in the batch."""
    assert len(pred_verts) == len(target_verts)
    error_per_vert = np.sqrt(np.sum((target_verts - pred_verts) ** 2, axis=2))
    return np.mean(error_per_vert, axis=1)


torsal_length = 0.5127067


def compute_pck(pred_joints, gt_joints, threshold):
    # (B, N, 3), (B, N, 3)
    B = len(pred_joints)
    pred_joints = pred_joints - pred_joints[:, :1, :]
    gt_joints = gt_joints - gt_joints[:, :1, :]

    distance = np.sqrt(((pred_joints - gt_joints) ** 2).sum(-1))  # (B, N)
    correct = distance < threshold * torsal_length
    correct = (correct.sum(0) / B).mean()
    return correct


def compute_frame_pck(pred_joints, gt_joints, threshold):
    pred_joints = pred_joints - pred_joints[:, :1, :]
    gt_joints = gt_joints - gt_joints[:, :1, :]

    distance = np.sqrt(((pred_joints - gt_joints) ** 2).sum(-1))  # (B, N)
    correct = distance < threshold * torsal_length
    correct = correct.mean(-1)
    return correct


@torch.no_grad()
def output_metric(pred_poses, gt_poses):
    if len(pred_poses) != len(gt_poses) or not len(pred_poses):
        raise ValueError('Expected matching, non-empty prediction and ground truth arrays')

    # Keep only joint coordinates and per-frame errors across batches.
    smpl = SMPL().cuda()
    pred_joints, gt_joints, vertex_errors = [], [], []
    batch_size = 128
    for start in range(0, len(pred_poses), batch_size):
        batch = slice(start, start + batch_size)
        pred = torch.as_tensor(pred_poses[batch], dtype=torch.float32, device='cuda')
        gt = torch.as_tensor(gt_poses[batch], dtype=torch.float32, device='cuda')
        betas = pred.new_zeros(len(pred), 10)
        pred_mesh = smpl(pred, betas)
        gt_mesh = smpl(gt, betas)
        pred_joints.append(smpl.get_full_joints(pred_mesh).cpu().numpy())
        gt_joints.append(smpl.get_full_joints(gt_mesh).cpu().numpy())
        vertex_errors.append(compute_error_verts(pred_mesh.cpu().numpy(), gt_mesh.cpu().numpy()))

    pred_joints = np.concatenate(pred_joints)
    gt_joints = np.concatenate(gt_joints)
    m2mm = 1000

    mpjpe, pa_mpjpe = compute_errors(gt_joints, pred_joints)
    mpjpe = np.mean(mpjpe) * m2mm
    pa_mpjpe = np.mean(pa_mpjpe) * m2mm
    pve = np.mean(np.concatenate(vertex_errors)) * m2mm
    pck_30 = compute_pck(pred_joints, gt_joints, 0.3)
    pck_50 = compute_pck(pred_joints, gt_joints, 0.5)

    print(f"   MPJPE (mm): {mpjpe}")
    print(f"PA-MPJPE (mm): {pa_mpjpe}")
    print(f"     PVE (mm): {pve}")
    print(f"    PCK (30%): {pck_30}")
    print(f"    PCK (50%): {pck_50}")
    print()
