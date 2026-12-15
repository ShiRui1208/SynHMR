import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1, activation="relu"):
        super().__init__()

        # Self-attention links joint and vertex queries.
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-Attention (Interacting with Point Cloud Features)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, query_pos, src, src_pos):
        """
            tgt: (Q, B, C) - Joint and vertex embeddings
            query_pos: (Q, B, C) - Encoding of current joint and vertex coordinates
            src: (L_points, B, C) - Point Cloud Features (K, V)
            src_pos: (L_points, B, C) - Position Encoding from Point Cloud Coordinates (K_pos)
        """

        # 1. Self Attention
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, tgt)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # 2. Cross Attention (Geometry-Aware)
        # Q = Query features + query position encoding
        # K = Point features + Point Position
        # V = Point features
        q = self.with_pos_embed(tgt, query_pos)
        k = self.with_pos_embed(src, src_pos)

        tgt2 = self.cross_attn(q, k, src)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # 3. FFN
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class FourierEmbedding(nn.Module):
    def __init__(self, input_dim, hidden_dim, scale=10.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.register_buffer('B', torch.randn(input_dim, hidden_dim // 2) * scale)

    def forward(self, x):
        # x: (..., 3)
        x_proj = (2 * 3.14159265359 * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class TransformerDecoder(nn.Module):
    def __init__(self, num_layers=6, d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1):
        super().__init__()

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers


        self.pos_embed = FourierEmbedding(3, d_model, scale=10.0)

        self.pos_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )


        # Regressor head for each layer (predicting offsets)
        # Input: d_model, Output: 3 (dx, dy, dz)
        self.offset_embed = _get_clones(nn.Linear(d_model, 3), num_layers)

        # Initialize output layer to 0 (start with no offset)
        for layer in self.offset_embed:
            nn.init.constant_(layer.weight, 0)
            nn.init.constant_(layer.bias, 0)

    def forward(self, tgt, coarse_joints, src_feats, src_coords):
        """
            tgt: (B, Q, C) - Joint and SMPL vertex embeddings
            coarse_joints: (B, Q, 3) - From MLP
            src_feats: (B, N_points, C) - From P++
            src_coords: (B, N_points, 3) - From P++
        """

        # Permute for MultiheadAttention (queries or points first)
        # (B, N, C) -> (N, B, C)
        tgt = tgt.permute(1, 0, 2)
        src = src_feats.permute(1, 0, 2)


        # Encode Point Cloud Position (Shared across layers)

        src_pos_feat = self.pos_embed(src_coords)
        src_pos = self.pos_mlp(src_pos_feat).permute(1, 0, 2)  # MLP + Permute: (N, B, d_model)


        query_coords = coarse_joints  # (B, Q, 3)

        output = tgt

        for i, layer in enumerate(self.layers):
            # Recompute positional encodings for all queries.

            query_pos_feat = self.pos_embed(query_coords)  # (B, Q, d_model)
            query_pos = self.pos_mlp(query_pos_feat).permute(1, 0, 2)  # (Q, B, d_model)

            # Transformer Layer Forward
            output = layer(output, query_pos, src, src_pos)

            # Predict a 3D offset for each query.
            # output: (Q, B, C) -> permute back to (B, Q, C) for linear
            layer_output = output.permute(1, 0, 2)
            offset = self.offset_embed[i](layer_output)  # (B, Q, 3)

            # Update the joint and vertex coordinates.
            query_coords = query_coords + offset

        # Return all refined coordinates and their features.
        # query_coords: (B, Q, 3)
        # output: (Q, B, C) -> permute to (B, Q, C)
        return query_coords, output.permute(1, 0, 2)
