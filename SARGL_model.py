# -*- coding: utf-8 -*-
"""Audited SARGL mini-batch model: relation-aware, layer-wise GraphSAGE."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    def __init__(self, din, dout, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, dout), nn.BatchNorm1d(dout),
                                  nn.ELU(), nn.Dropout(dropout))
    def forward(self, x): return self.net(x)


class RelationSAGEBlock(nn.Module):
    """One relation-aware SAGE layer. Block dst nodes are a prefix of src nodes."""
    def __init__(self, in_dim, out_dim, num_relations=2, dropout=0.3):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.rel_linears = nn.ModuleList([
            nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_relations)
        ])
        self.rel_score = nn.Linear(in_dim, num_relations)
        self.norm = nn.BatchNorm1d(out_dim)
        self.residual = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_src, block):
        dst_count = block["dst_count"]
        x_dst = x_src[:dst_count]
        rel_edges = block["relations"]
        rel_means = []
        rel_present = []
        for rid, edge in enumerate(rel_edges):
            agg = x_dst.new_zeros((dst_count, x_src.size(-1)))
            deg = x_dst.new_zeros((dst_count, 1))
            if edge.numel():
                src, dst = edge[0], edge[1]
                edge_w = block["weights"][rid].to(dtype=x_src.dtype).clamp_min(0)
                msg = x_src.index_select(0, src) * edge_w.unsqueeze(-1)
                agg.index_add_(0, dst, msg)
                deg.index_add_(0, dst, edge_w.unsqueeze(-1))
            present = deg.squeeze(-1) > 0
            rel_means.append(agg / deg.clamp_min(1e-8))
            rel_present.append(present)
        means = torch.stack(rel_means, dim=1)             # [Ndst,R,D]
        present = torch.stack(rel_present, dim=1)         # [Ndst,R]
        scores = self.rel_score(x_dst)
        scores = scores.masked_fill(~present, -1e4)
        weights = torch.softmax(scores, dim=1) * present.to(scores.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        rel_out = x_dst.new_zeros((dst_count, self.self_linear.out_features))
        for rid, linear in enumerate(self.rel_linears):
            rel_out = rel_out + weights[:, rid:rid+1] * linear(means[:, rid])
        out = self.self_linear(x_dst) + rel_out
        return self.residual(x_dst) + self.dropout(F.elu(self.norm(out)))


class DescriptionFusion(nn.Module):
    def __init__(self, hidden_dim, text_dim, dropout):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(text_dim, hidden_dim, bias=False)
        self.value = nn.Linear(text_dim, hidden_dim, bias=False)
        self.transform = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_h, description, description_mask):
        q = F.normalize(self.query(graph_h), dim=-1, eps=1e-8)
        k = F.normalize(self.key(description), dim=-1, eps=1e-8)
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True))
        gate = gate * description_mask.to(gate.dtype).unsqueeze(-1)
        fused = graph_h + self.dropout(self.transform(gate * self.value(description)))
        return self.norm(fused), gate.squeeze(-1)


class RepresentationEncoder(nn.Module):
    def __init__(self, profile_dim=16, behavior_dim=8, text_dim=768,
                 hidden_dim=128, num_layers=3, num_relations=2, dropout=0.3):
        super().__init__()
        self.profile_proj = Projector(profile_dim, hidden_dim, dropout)
        self.behavior_proj = Projector(behavior_dim, hidden_dim, dropout)
        self.tweet_proj = Projector(text_dim, hidden_dim, dropout)
        self.input_norm = nn.BatchNorm1d(hidden_dim * 3)
        self.layers = nn.ModuleList([
            RelationSAGEBlock(hidden_dim * 3 if i == 0 else hidden_dim,
                              hidden_dim, num_relations, dropout)
            for i in range(num_layers)
        ])
        self.graph_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ELU(), nn.Dropout(dropout))
        self.fusion = DescriptionFusion(hidden_dim, text_dim, dropout)

    def forward_blocks(self, profile, behavior, tweet, tweet_mask,
                       output_description, output_description_mask, blocks):
        tweet_h = self.tweet_proj(tweet)
        tweet_h = tweet_h * tweet_mask.to(tweet_h.dtype).unsqueeze(-1)
        h = self.input_norm(torch.cat([
            self.profile_proj(profile), self.behavior_proj(behavior),
            tweet_h], dim=-1))
        if len(blocks) != len(self.layers):
            raise ValueError("Number of sampled blocks must equal encoder layers.")
        for layer, block in zip(self.layers, blocks):
            h = layer(h, block)
        graph_h = self.graph_projection(h)
        fused, gate = self.fusion(graph_h, output_description, output_description_mask)
        return {"graph": graph_h, "fused": fused, "description_gate": gate}


class MLP(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, din), nn.BatchNorm1d(din),
                                  nn.ReLU(inplace=False), nn.Linear(din, dout))
    def forward(self, x): return self.net(x)


class SARGLFinalMiniBatch(nn.Module):
    def __init__(self, profile_dim=16, behavior_dim=8, text_dim=768,
                 hidden_dim=128, projection_dim=128, num_layers=3,
                 num_relations=2, dropout=0.3, byol_momentum=0.996):
        super().__init__()
        self.encoder = RepresentationEncoder(profile_dim, behavior_dim, text_dim,
            hidden_dim, num_layers, num_relations, dropout)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2),
            nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden_dim//2, 2))
        self.online_projector = MLP(hidden_dim, projection_dim)
        self.predictor = MLP(projection_dim, projection_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        self.byol_momentum = float(byol_momentum)
        self.align_graph = nn.Linear(hidden_dim, projection_dim)
        self.align_description = nn.Linear(text_dim, projection_dim)
        self.freeze_target()

    def freeze_target(self):
        for p in self.target_encoder.parameters(): p.requires_grad_(False)
        for p in self.target_projector.parameters(): p.requires_grad_(False)
        self.target_encoder.eval()
        self.target_projector.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        self.target_projector.eval()
        return self

    def encode_online(self, view):
        return self.encoder.forward_blocks(
            view["profile"], view["behavior"], view["tweet"], view["tweet_mask"],
            view["output_description"], view["output_description_mask"], view["blocks"])

    @torch.no_grad()
    def encode_target(self, view):
        out = self.target_encoder.forward_blocks(
            view["profile"], view["behavior"], view["tweet"], view["tweet_mask"],
            view["output_description"], view["output_description_mask"], view["blocks"])
        return F.normalize(self.target_projector(out["fused"]), dim=-1, eps=1e-8)

    def project_online(self, fused):
        return F.normalize(self.predictor(self.online_projector(fused)), dim=-1, eps=1e-8)

    @torch.no_grad()
    def update_target(self):
        m = self.byol_momentum
        for online, target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            target.mul_(m).add_(online, alpha=1-m)
        for online, target in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            target.mul_(m).add_(online, alpha=1-m)
        # EMA floating running statistics; copy integer counters.
        for online, target in zip(self.encoder.buffers(), self.target_encoder.buffers()):
            if target.is_floating_point(): target.mul_(m).add_(online, alpha=1-m)
            else: target.copy_(online)
        for online, target in zip(self.online_projector.buffers(), self.target_projector.buffers()):
            if target.is_floating_point(): target.mul_(m).add_(online, alpha=1-m)
            else: target.copy_(online)
        self.freeze_target()

    def alignment_loss(self, graph, description, description_mask, node_mask):
        valid = description_mask.bool() & node_mask.bool()
        if not valid.any(): return graph.new_zeros(())
        g = F.normalize(self.align_graph(graph[valid]), dim=-1, eps=1e-8)
        d = F.normalize(self.align_description(description[valid]), dim=-1, eps=1e-8)
        return (1 - (g*d).sum(-1)).mean()

    @staticmethod
    def byol_distance(pred, target):
        return 2 - 2*(F.normalize(pred,dim=-1,eps=1e-8) *
                      F.normalize(target.detach(),dim=-1,eps=1e-8)).sum(-1)
