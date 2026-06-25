import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
# =====================================================
# Enhanced Feature Projector
# =====================================================
class FeatureProjector(nn.Module):
    def __init__(self, feat_dims_list, hidden_dim, dropout=0.3):
        super().__init__()
        self.projectors = nn.ModuleList()
        self.bns = nn.ModuleList()
        for dim in feat_dims_list:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ELU(),
                nn.Dropout(dropout)
            ))
        self.act = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim * len(feat_dims_list)

    def forward(self, feat_list):
        projected = []
        for i, feat in enumerate(feat_list):
            out = self.projectors[i](feat)
            projected.append(out)
        return torch.cat(projected, dim=1)

# =====================================================
#  Cross Modal Fusion
# =====================================================
import torch
import torch.nn as nn

class CrossModalGatedFusion(nn.Module):

    def __init__(
        self,
        feat_dim,
        desc_dim,
        hidden_dim,
        dropout=0.3
    ):
        super(CrossModalGatedFusion, self).__init__()

        self.W_Q = nn.Linear(feat_dim, hidden_dim)
        self.W_K = nn.Linear(desc_dim, hidden_dim)
        self.W_U = nn.Linear(desc_dim, hidden_dim)

        self.W_O = nn.Linear(hidden_dim, hidden_dim)

        self.W_r = nn.Linear(feat_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_feat, desc_emb):
        """
        x_feat   : (N, feat_dim)
        desc_emb : (N, desc_dim)
        """

        q_i = self.W_Q(x_feat)      # (N, d)
        k_i = self.W_K(desc_emb)    # (N, d)
        u_i = self.W_U(desc_emb)    # (N, d)

        alpha_i = torch.sigmoid(
            torch.sum(
                q_i * k_i,
                dim=-1,
                keepdim=True
            )
        )

        t_tilde = alpha_i * u_i


        t_hat = self.dropout(
            self.W_O(t_tilde)
        )

        h_hat = self.W_r(x_feat)
        z = self.norm(
            t_hat + h_hat
        )

        return z

# =====================================================
# Enhanced Graph Encoder with Residual Connections
# =====================================================
class GraphEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        self.layers.append(SAGEConv(in_dim, hidden_dim))
        self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.activations.append(nn.ELU())
        self.dropouts.append(nn.Dropout(0.3))

        for _ in range(num_layers - 2):
            self.layers.append(SAGEConv(hidden_dim, hidden_dim))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
            self.activations.append(nn.ELU())
            self.dropouts.append(nn.Dropout(0.3))

        self.layers.append(SAGEConv(hidden_dim, out_dim))
        self.norms.append(nn.BatchNorm1d(out_dim))
        self.activations.append(nn.ELU())
        self.dropouts.append(nn.Dropout(0.3))

        self.shortcuts = nn.ModuleList()
        if in_dim != hidden_dim:
            self.shortcuts.append(nn.Linear(in_dim, hidden_dim))
        else:
            self.shortcuts.append(nn.Identity())

        for _ in range(num_layers - 2):
            self.shortcuts.append(nn.Identity())

        if hidden_dim != out_dim:
            self.shortcuts.append(nn.Linear(hidden_dim, out_dim))
        else:
            self.shortcuts.append(nn.Identity())

    def forward(self, x, edge_index, edge_mask=None):
        if edge_mask is not None:
            keep = edge_mask > 0
            edge_index = edge_index[:, keep]
            if edge_index.size(1) == 0:
                edge_index = torch.stack([torch.arange(x.size(0), device=x.device),
                                         torch.arange(x.size(0), device=x.device)], dim=0)

        for i, (conv, norm, act, drop, shortcut) in enumerate(zip(
            self.layers, self.norms, self.activations, self.dropouts, self.shortcuts
        )):
            identity = x
            x = conv(x, edge_index)
            x = norm(x)
            x = act(x)
            x = drop(x)
            if i < len(self.shortcuts)-1:
                identity = shortcut(identity)
                x = x + identity
        return x

# =====================================================
# MLP Projector/Predictor
# =====================================================
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, out_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)

# =====================================================
# Improved Loss Functions
# =====================================================
def byol_loss(p, z):
    p = F.normalize(p, dim=1)
    z = F.normalize(z.detach(), dim=1)
    return 2 - 2 * (p * z).sum(dim=1).mean()

def alignment_loss(a, b):
    """Cosine similarity based alignment loss"""
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return (1 - (a * b).sum(dim=1)).mean()  # 1 - cosine_sim

# =====================================================
# Main Model with Improvements
# =====================================================
class SocialBotDetectionModel(nn.Module):
    def __init__(
        self,
        feat_dims_list,
        desc_dim,
        hidden_dim=256,
        emb_dim=128,
        num_classes=2,
        ema_momentum=0.996,
        align_weight=1.0,
        edge_mask_ratio=0.3,
        relation_weight=0.5,
        temperature=0.5,
        dropout=0.3,
        num_graph_layers=3
    ):
        super().__init__()
        self.m = ema_momentum
        self.align_weight = align_weight
        self.edge_mask_ratio = edge_mask_ratio
        self.relation_weight = relation_weight
        self.temperature = temperature

        self.feature_projector = FeatureProjector(feat_dims_list, hidden_dim, dropout)
        fused_feat_dim = self.feature_projector.out_dim

        self.encoder = GraphEncoder(fused_feat_dim, hidden_dim, emb_dim, num_graph_layers)
        self.feat_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        self.fusion = CrossModalGatedFusion(hidden_dim, desc_dim, hidden_dim, dropout=dropout)
        self.projector = MLP(hidden_dim, hidden_dim, 128, dropout)
        self.predictor = MLP(128, hidden_dim, 128, dropout)

        # Target network (EMA)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_feat_proj = copy.deepcopy(self.feat_proj)
        self.target_fusion = copy.deepcopy(self.fusion)
        self.target_projector = copy.deepcopy(self.projector)
        for m in [self.target_encoder, self.target_feat_proj,
                  self.target_fusion, self.target_projector]:
            for p in m.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

        # Alignment modules (fixed: direct projection, no broken attention pooling)
        self.fused_proj = MLP(hidden_dim, hidden_dim, 128, dropout)
        self.desc_proj = nn.Sequential(
            nn.Linear(desc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )

    @torch.no_grad()
    def update_target_network(self):
        for online, target in [
            (self.encoder, self.target_encoder),
            (self.feat_proj, self.target_feat_proj),
            (self.fusion, self.target_fusion),
            (self.projector, self.target_projector),
        ]:
            for op, tp in zip(online.parameters(), target.parameters()):
                tp.data = self.m * tp.data + (1 - self.m) * op.data

    def improved_relation_edge_mask(self, node_repr, edge_index, ratio):
        src, dst = edge_index
        with torch.no_grad():
            h_src = F.normalize(node_repr[src], dim=1)
            h_dst = F.normalize(node_repr[dst], dim=1)
            sim = F.cosine_similarity(h_src, h_dst, dim=1)

            if len(sim) > 1:
                # Keep exactly (1 - ratio) proportion of edges with highest similarity
                k = max(1, int(len(sim) * (1 - ratio)))
                values, indices = torch.topk(sim, k)
                mask = torch.zeros_like(sim)
                mask[indices] = 1.0
            else:
                mask = torch.ones_like(sim).float()
            return mask

    def forward(
        self,
        feat_list,
        desc_emb,
        edge_index,
        implicit_edge_index=None,
        mask_ratio=0.15,
        eval_mode=False,
    ):
        x = self.feature_projector(feat_list)

        if eval_mode:
            node_emb = self.encoder(x, edge_index)
            fused_feat = self.feat_proj(node_emb)
            z = self.fusion(fused_feat, desc_emb)
            logits = self.classifier(z)
            return logits, torch.tensor(0.0, device=x.device), z.detach()

        # ========== Training Mode ==========
        # View 1: feature masking
        x1 = x.clone()
        mask = torch.rand_like(x1) < mask_ratio
        x1[mask] = 0
        node_emb1 = self.encoder(x1, edge_index)
        fused_feat1 = self.feat_proj(node_emb1)
        z1 = self.fusion(fused_feat1, desc_emb)

        # View 2: edge masking
        edge_index2 = edge_index
        if implicit_edge_index is not None and implicit_edge_index.size(1) > 0:
            edge_index2 = torch.cat([edge_index, implicit_edge_index], dim=1)

        with torch.no_grad():
            temp_emb = self.feat_proj(self.encoder(x, edge_index2))
        edge_mask = self.improved_relation_edge_mask(temp_emb, edge_index2, self.edge_mask_ratio)

        node_emb2 = self.encoder(x, edge_index2, edge_mask)
        fused_feat2 = self.feat_proj(node_emb2)
        z2_online = self.fusion(fused_feat2, desc_emb)

        # Target network projections
        with torch.no_grad():
            node_emb1_t = self.target_encoder(x1, edge_index)
            fused_feat1_t = self.target_feat_proj(node_emb1_t)
            z1_target = self.target_fusion(fused_feat1_t, desc_emb)
            t1 = self.target_projector(z1_target)

            node_emb2_t = self.target_encoder(x, edge_index2, edge_mask)
            fused_feat2_t = self.target_feat_proj(node_emb2_t)
            z2_target = self.target_fusion(fused_feat2_t, desc_emb)
            t2 = self.target_projector(z2_target)

        logits = self.classifier((z1 + z2_online) / 2)

        # BYOL instance loss
        p1 = self.predictor(self.projector(z1))
        p2 = self.predictor(self.projector(z2_online))
        loss_instance = byol_loss(p1, t2) + byol_loss(p2, t1)

        # Relation loss (if implicit edges exist)
        loss_relation = torch.tensor(0.0, device=x.device)
        if implicit_edge_index is not None and implicit_edge_index.size(1) > 0:
            src, dst = implicit_edge_index
            loss_relation = (byol_loss(p2[src], t2[dst]) + byol_loss(p2[dst], t2[src])) / 2

        # Alignment loss (fixed: direct projection instead of broken attention pooling)
        desc_proj = self.desc_proj(desc_emb)
        loss_align = alignment_loss(
            self.fused_proj(z1),
            self.fused_proj(desc_proj)
        )

        total_ssl_loss = (
            loss_instance
            + self.relation_weight * loss_relation
            + self.align_weight * loss_align
        )

        return logits, total_ssl_loss, z1.detach()