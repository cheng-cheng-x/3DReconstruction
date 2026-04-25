from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class EdgeMPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.msg_lin = nn.Linear(hidden_dim, hidden_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        if edge_src.numel() == 0:
            return h
        msg_j = self.msg_lin(h[edge_dst])
        g = torch.sigmoid(self.edge_gate(edge_feat))
        m_ij = msg_j * g
        agg = torch.zeros_like(h)
        agg.index_add_(0, edge_src, m_ij)
        deg = torch.zeros((h.shape[0],), dtype=h.dtype, device=h.device)
        deg.index_add_(0, edge_src, torch.ones_like(edge_src, dtype=h.dtype))
        deg = torch.clamp(deg, min=1.0).unsqueeze(1)
        delta = self.upd(torch.cat([h, agg / deg], dim=1))
        return h + delta


class EllipsoidMPNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList([EdgeMPNNLayer(hidden_dim, edge_dim, dropout) for _ in range(max(1, int(layers)))])
        self.head_dxdy = nn.Linear(hidden_dim, 2)  # dx,dy
        self.head_z_cell = nn.Linear(hidden_dim, 1)  # z_cell_raw
        self.head_z_nuc = nn.Linear(hidden_dim, 1)  # z_nuc_raw
        self.head_diag = nn.Linear(hidden_dim, 3)  # l11,l22,l33 raw
        self.head_off = nn.Linear(hidden_dim, 3)  # l21,l31,l32

    def forward(self, x: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, edge_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.enc(x)
        for lyr in self.layers:
            h = lyr(h, edge_src=edge_src, edge_dst=edge_dst, edge_feat=edge_feat)
        dxdy = self.head_dxdy(h)
        z_cell_raw = self.head_z_cell(h).squeeze(1)
        z_nuc_raw = self.head_z_nuc(h).squeeze(1)
        d = self.head_diag(h)
        o = self.head_off(h)
        return {
            "dxdy": dxdy,
            "z_cell_raw": z_cell_raw,
            "z_nuc_raw": z_nuc_raw,
            "diag_raw": d,
            "off": o,
        }
