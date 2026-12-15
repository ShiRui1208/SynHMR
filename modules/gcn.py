import numpy as np
import torch
import torch.nn as nn


def get_hop_distance(num_node, edge, max_hop=1):
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1

    # compute hop steps
    hop_dis = np.zeros((num_node, num_node)) + np.inf
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = (np.stack(transfer_mat) > 0)
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis


def normalize_digraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD


class Graph():
    """Normalized SMPL joint graph."""

    def __init__(self,
                 max_hop=1,
                 dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation

        self.get_edge()
        self.hop_dis = get_hop_distance(
            self.num_node, self.edge, max_hop=max_hop)
        self.get_adjacency()

    def __str__(self):
        return str(self.A)

    def get_edge(self):
        self.num_node = 24
        self_link = [(i, i) for i in range(self.num_node)]
        neighbor_link = [(1, 0), (2, 0), (3, 0), (4, 1), (5, 2), (6, 3), (7, 4), (8, 5), (9, 6), (10, 7), (11, 8), (
            12, 9), (13, 9), (14, 9), (15, 12), (16, 13), (17, 14), (18, 16), (19, 17), (20, 18), (21, 19), (22, 20),
                         (23, 21)]
        self.edge = self_link + neighbor_link
        self.center = 0

    def get_adjacency(self):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1

        self.A = normalize_digraph(adjacency)


class GCNLayer(nn.Module):

    def __init__(self, c_in, c_out):
        super().__init__()
        self.linear = nn.Linear(c_in, c_out)

    def forward(self, x, A):
        # x: (B, N, C_in)
        # A: (N, N)

        # (N, N) x (B, N, C_in) -> (B, N, C_in)
        x = torch.einsum('vw,bwc->bvc', (A, x))

        # (B, N, C_in) -> (B, N, C_out)
        x = self.linear(x)
        return x


class GCN(nn.Module):

    def __init__(self, in_channels):
        super().__init__()

        self.graph = Graph()
        A = torch.tensor(self.graph.A, dtype=torch.float32,
                         requires_grad=False)
        self.register_buffer('A', A)  # (N, N)

        self.gcn_networks = nn.ModuleList((
            GCNLayer(in_channels, 256),
            GCNLayer(256, 128),
            GCNLayer(128, 64),
        ))

        self.relu = nn.ReLU(inplace=True)

        self.fcn = nn.Linear(64, 6)

    def forward(self, x):

        for gcn in self.gcn_networks:
            x = self.relu(gcn(x, self.A))

        # fcn: (B, N, 64) -> (B, N, 6)
        x = self.fcn(x)

        return x


class JointGraphBlock(nn.Module):
    """Aggregate features on the joint graph, then mix channels per joint."""

    def __init__(self, in_channels, out_channels, partitions, residual=True, dropout=0.):
        super().__init__()
        self.project = nn.Conv1d(in_channels, partitions * out_channels, 1)
        self.mix = nn.Sequential(
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout),
        )
        self.residual = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
        ) if residual else None

    def forward(self, x, adjacency):
        batch, _, joints = x.shape
        features = self.project(x).reshape(batch, adjacency.size(0), -1, joints)
        features = torch.einsum('bkcv,kvw->bcw', features, adjacency).contiguous()
        out = self.mix(features)
        if self.residual is not None:
            out = out + self.residual(x)
        return torch.relu(out)


class JointGCN(nn.Module):
    """Regress 6D rotations from single-frame joint features [B, 24, C]."""

    def __init__(self, in_channels):
        super().__init__()
        graph = Graph()
        # Partition edges by pelvis distance, with distances beyond one hop tied.
        distance = graph.hop_dis[:, graph.center]
        neighbors = graph.hop_dis == 1
        partitions = np.stack([
            graph.hop_dis == 0,
            neighbors & (distance[:, None] >= distance[None, :]),
            neighbors & (distance[:, None] < distance[None, :]),
        ])
        adjacency = torch.tensor(partitions * graph.A, dtype=torch.float32)
        self.register_buffer('A', adjacency)
        self.data_bn = nn.BatchNorm1d(in_channels * graph.num_node)
        self.blocks = nn.ModuleList([
            JointGraphBlock(in_channels, 256, len(adjacency), residual=False),
            JointGraphBlock(256, 128, len(adjacency), dropout=0.5),
            JointGraphBlock(128, 64, len(adjacency), dropout=0.5),
        ])
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.ones_like(adjacency)) for _ in self.blocks
        ])
        self.fcn = nn.Conv1d(64, 6, 1)

    def forward(self, x):
        batch, joints, channels = x.shape
        x = self.data_bn(x.reshape(batch, joints * channels))
        x = x.reshape(batch, joints, channels).transpose(1, 2).contiguous()
        for block, importance in zip(self.blocks, self.edge_importance):
            x = block(x, self.A * importance)
        return self.fcn(x).transpose(1, 2)


def convert_legacy_joint_weights(state):
    """Map old checkpoint tensors to the equivalent single-frame filters."""
    prefix = 'pose_s2.st_gcn_networks.'
    if not any(k.startswith(prefix) for k in state):
        return state
    converted = {}
    for key, value in state.items():
        if key.startswith(prefix) or key == 'pose_s2.fcn.weight':
            key = key.replace(prefix, 'pose_s2.blocks.')
            key = key.replace('.gcn.conv.', '.project.').replace('.tcn.', '.mix.')
            # Only the center coefficient contributes for a single frame.
            if value.ndim == 4 and value.shape[2:] in ((1, 1), (5, 1)):
                value = value[:, :, value.size(2) // 2, :].contiguous()
        if key in converted:
            raise ValueError(f'Duplicate checkpoint key: {key}')
        converted[key] = value
    return converted
