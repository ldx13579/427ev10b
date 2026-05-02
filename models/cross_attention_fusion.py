import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import numpy as np


class CrossAttention(nn.Module):
    def __init__(self, 
                 query_dim: int,
                 key_dim: int,
                 value_dim: Optional[int] = None,
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        value_dim = value_dim or key_dim
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"
        
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.value_proj = nn.Linear(value_dim, hidden_dim)
        
        self.out_proj = nn.Linear(hidden_dim, query_dim)
        
        self.scale = self.head_dim ** -0.5
        self.dropout = nn.Dropout(dropout)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, 
                query: torch.Tensor,
                key: torch.Tensor,
                value: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Q_len, Q_dim = query.shape
        _, K_len, K_dim = key.shape
        
        if value is None:
            value = key
        
        Q = self.query_proj(query)
        K = self.key_proj(key)
        V = self.value_proj(value)
        
        Q = Q.view(B, Q_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(B, K_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(B, K_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, V)
        
        output = output.permute(0, 2, 1, 3).contiguous()
        output = output.view(B, Q_len, self.hidden_dim)
        
        output = self.out_proj(output)
        
        attn_weights = attn_weights.mean(dim=1)
        
        return output, attn_weights


class CrossAttentionBlock(nn.Module):
    def __init__(self,
                 rgb_dim: int,
                 skeleton_dim: int,
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 norm_layer: type = nn.LayerNorm):
        super().__init__()
        
        self.norm1_rgb = norm_layer(rgb_dim)
        self.norm1_skel = norm_layer(skeleton_dim)
        
        self.rgb2skel_attn = CrossAttention(
            query_dim=skeleton_dim,
            key_dim=rgb_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.skel2rgb_attn = CrossAttention(
            query_dim=rgb_dim,
            key_dim=skeleton_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.norm2_rgb = norm_layer(rgb_dim)
        self.norm2_skel = norm_layer(skeleton_dim)
        
        mlp_hidden_rgb = int(rgb_dim * mlp_ratio)
        mlp_hidden_skel = int(skeleton_dim * mlp_ratio)
        
        self.mlp_rgb = nn.Sequential(
            nn.Linear(rgb_dim, mlp_hidden_rgb),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_rgb, rgb_dim),
            nn.Dropout(dropout)
        )
        
        self.mlp_skel = nn.Sequential(
            nn.Linear(skeleton_dim, mlp_hidden_skel),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_skel, skeleton_dim),
            nn.Dropout(dropout)
        )
        
        self.drop_path = DropPath(dropout) if dropout > 0. else nn.Identity()
    
    def forward(self, 
                rgb_features: torch.Tensor,
                skeleton_features: torch.Tensor,
                return_attn_weights: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[dict]]:
        B, T_rgb, C_rgb = rgb_features.shape
        B, T_skel, C_skel = skeleton_features.shape
        
        rgb_norm = self.norm1_rgb(rgb_features)
        skel_norm = self.norm1_skel(skeleton_features)
        
        rgb_to_skel, attn_rgb2skel = self.rgb2skel_attn(
            query=skel_norm,
            key=rgb_norm
        )
        
        skel_to_rgb, attn_skel2rgb = self.skel2rgb_attn(
            query=rgb_norm,
            key=skel_norm
        )
        
        skeleton_features = skeleton_features + self.drop_path(rgb_to_skel)
        rgb_features = rgb_features + self.drop_path(skel_to_rgb)
        
        rgb_features = rgb_features + self.drop_path(self.mlp_rgb(self.norm2_rgb(rgb_features)))
        skeleton_features = skeleton_features + self.drop_path(self.mlp_skel(self.norm2_skel(skeleton_features)))
        
        if return_attn_weights:
            attn_info = {
                'rgb_to_skeleton': attn_rgb2skel,
                'skeleton_to_rgb': attn_skel2rgb
            }
            return rgb_features, skeleton_features, attn_info
        
        return rgb_features, skeleton_features, None


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0. and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class GatedFusion(nn.Module):
    def __init__(self,
                 rgb_dim: int,
                 skeleton_dim: int,
                 output_dim: int,
                 hidden_dim: int = 1024,
                 num_fusion_layers: int = 2,
                 dropout: float = 0.5):
        super().__init__()
        
        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.skel_proj = nn.Sequential(
            nn.Linear(skeleton_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.gate_rgb = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        self.gate_skel = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        fusion_layers = []
        for _ in range(num_fusion_layers):
            fusion_layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ))
        self.fusion_layers = nn.Sequential(*fusion_layers)
        
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, 
                rgb_features: torch.Tensor,
                skeleton_features: torch.Tensor,
                return_gates: bool = False) -> Tuple[torch.Tensor, Optional[dict]]:
        if rgb_features.dim() == 3:
            rgb_pooled = rgb_features.mean(dim=1)
            skel_pooled = skeleton_features.mean(dim=1)
        else:
            rgb_pooled = rgb_features
            skel_pooled = skeleton_features
        
        rgb_h = self.rgb_proj(rgb_pooled)
        skel_h = self.skel_proj(skel_pooled)
        
        combined = torch.cat([rgb_h, skel_h], dim=-1)
        
        gate_rgb = self.gate_rgb(combined)
        gate_skel = self.gate_skel(combined)
        
        gated_rgb = rgb_h * gate_rgb
        gated_skel = skel_h * gate_skel
        
        fused = gated_rgb + gated_skel
        
        fused = self.fusion_layers(fused)
        
        output = self.final_proj(fused)
        
        if return_gates:
            gate_info = {
                'rgb_gate': gate_rgb,
                'skeleton_gate': gate_skel
            }
            return output, gate_info
        
        return output, None


class CrossAttentionFusionModel(nn.Module):
    def __init__(self,
                 rgb_dim: int = 768,
                 skeleton_dim: int = 512,
                 hidden_dim: int = 512,
                 num_cross_blocks: int = 2,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 fusion_hidden_dim: int = 1024,
                 num_fusion_layers: int = 2,
                 output_dim: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        
        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        self.skel_proj = nn.Sequential(
            nn.Linear(skeleton_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        self.cross_attention_blocks = nn.ModuleList([
            CrossAttentionBlock(
                rgb_dim=hidden_dim,
                skeleton_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(num_cross_blocks)
        ])
        
        self.gated_fusion = GatedFusion(
            rgb_dim=hidden_dim,
            skeleton_dim=hidden_dim,
            output_dim=output_dim,
            hidden_dim=fusion_hidden_dim,
            num_fusion_layers=num_fusion_layers,
            dropout=dropout
        )
    
    def forward(self,
                rgb_features: torch.Tensor,
                skeleton_features: torch.Tensor,
                return_aux_outputs: bool = False) -> Tuple[torch.Tensor, Optional[dict]]:
        rgb_proj = self.rgb_proj(rgb_features)
        skel_proj = self.skel_proj(skeleton_features)
        
        attn_weights_list = []
        for block in self.cross_attention_blocks:
            if return_aux_outputs:
                rgb_proj, skel_proj, attn_info = block(rgb_proj, skel_proj, return_attn_weights=True)
                attn_weights_list.append(attn_info)
            else:
                rgb_proj, skel_proj, _ = block(rgb_proj, skel_proj, return_attn_weights=False)
        
        if return_aux_outputs:
            fused_features, gate_info = self.gated_fusion(rgb_proj, skel_proj, return_gates=True)
            
            aux_outputs = {
                'attention_weights': attn_weights_list,
                'gates': gate_info,
                'rgb_features_proj': rgb_proj,
                'skeleton_features_proj': skel_proj
            }
            return fused_features, aux_outputs
        
        fused_features, _ = self.gated_fusion(rgb_proj, skel_proj, return_gates=False)
        
        return fused_features, None
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())
