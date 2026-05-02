import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List, Dict
import numpy as np

from models.temporal_swin import TemporalSwinTransformer, TemporalSwinClassifier
from models.skeleton_stream import DualStreamSkeletonModule, LightweightPoseEstimator
from models.cross_attention_fusion import CrossAttentionFusionModel


class SwinSkeletonFusionModel(nn.Module):
    def __init__(self,
                 num_classes: int = 101,
                 rgb_patch_size: Tuple[int, int, int] = (2, 4, 4),
                 rgb_in_chans: int = 3,
                 rgb_embed_dim: int = 96,
                 rgb_depths: List[int] = [2, 2, 6, 2],
                 rgb_num_heads: List[int] = [3, 6, 12, 24],
                 rgb_window_size: Tuple[int, int, int] = (2, 7, 7),
                 rgb_drop_rate: float = 0.0,
                 rgb_drop_path_rate: float = 0.1,
                 pose_width_mult: float = 1.0,
                 skeleton_hidden_dim: int = 256,
                 skeleton_output_dim: int = 512,
                 temporal_hidden_dim: int = 512,
                 fusion_hidden_dim: int = 512,
                 fusion_num_cross_blocks: int = 2,
                 fusion_num_heads: int = 8,
                 fusion_mlp_ratio: float = 4.0,
                 fusion_output_dim: int = 1024,
                 fusion_dropout: float = 0.1,
                 classifier_dropout: float = 0.5,
                 freeze_pose_estimator: bool = False):
        super().__init__()
        
        self.freeze_pose_estimator = freeze_pose_estimator
        
        self.rgb_backbone = TemporalSwinTransformer(
            patch_size=rgb_patch_size,
            in_chans=rgb_in_chans,
            embed_dim=rgb_embed_dim,
            depths=rgb_depths,
            num_heads=rgb_num_heads,
            window_size=rgb_window_size,
            drop_rate=rgb_drop_rate,
            drop_path_rate=rgb_drop_path_rate
        )
        
        self.rgb_feature_dim = self.rgb_backbone.num_features
        
        self.skeleton_module = DualStreamSkeletonModule(
            in_channels=rgb_in_chans,
            pose_width_mult=pose_width_mult,
            skeleton_hidden_dim=skeleton_hidden_dim,
            skeleton_output_dim=skeleton_output_dim,
            temporal_hidden_dim=temporal_hidden_dim,
            temporal_output_dim=fusion_hidden_dim
        )
        
        self.skeleton_feature_dim = fusion_hidden_dim
        
        self.rgb_temporal_pool = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten()
        )
        
        self.rgb_temporal_proj = nn.Sequential(
            nn.Linear(self.rgb_feature_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim)
        )
        
        self.cross_attention_fusion = CrossAttentionFusionModel(
            rgb_dim=fusion_hidden_dim,
            skeleton_dim=fusion_hidden_dim,
            hidden_dim=fusion_hidden_dim,
            num_cross_blocks=fusion_num_cross_blocks,
            num_heads=fusion_num_heads,
            mlp_ratio=fusion_mlp_ratio,
            fusion_hidden_dim=fusion_output_dim,
            num_fusion_layers=2,
            output_dim=fusion_output_dim,
            dropout=fusion_dropout
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(fusion_output_dim, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _extract_rgb_temporal_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        
        if x.dim() == 5:
            if x.shape[1] == 3:
                pass
            elif x.shape[2] == 3:
                x = x.permute(0, 2, 1, 3, 4)
        
        spatial_features = self.rgb_backbone(x)
        
        B, C, T_p, H_p, W_p = spatial_features.shape
        
        temporal_features = spatial_features.mean(dim=(-1, -2))
        temporal_features = temporal_features.permute(0, 2, 1)
        
        temporal_features = self.rgb_temporal_proj(temporal_features)
        
        return temporal_features
    
    def forward(self, 
                x: torch.Tensor,
                return_pose_info: bool = False,
                return_fusion_info: bool = False,
                return_all_features: bool = False) -> Tuple[torch.Tensor, Optional[dict]]:
        aux_outputs = {}
        
        B, T, C, H, W = x.shape
        
        rgb_features = self._extract_rgb_temporal_features(x)
        
        if return_pose_info:
            skeleton_features, pose_info = self.skeleton_module(x, return_pose_info=True)
            aux_outputs['pose_info'] = pose_info
        else:
            skeleton_features = self.skeleton_module(x, return_pose_info=False)
        
        if rgb_features.shape[1] != skeleton_features.shape[1]:
            rgb_features = F.interpolate(
                rgb_features.permute(0, 2, 1),
                size=skeleton_features.shape[1],
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)
        
        if return_fusion_info or return_all_features:
            fused_features, fusion_info = self.cross_attention_fusion(
                rgb_features,
                skeleton_features,
                return_aux_outputs=True
            )
            aux_outputs['fusion_info'] = fusion_info
        else:
            fused_features, _ = self.cross_attention_fusion(
                rgb_features,
                skeleton_features,
                return_aux_outputs=False
            )
        
        logits = self.classifier(fused_features)
        
        if return_all_features:
            aux_outputs['rgb_features'] = rgb_features
            aux_outputs['skeleton_features'] = skeleton_features
            aux_outputs['fused_features'] = fused_features
        
        if aux_outputs:
            return logits, aux_outputs
        
        return logits
    
    def get_features(self, x: torch.Tensor, return_all: bool = False) -> torch.Tensor:
        rgb_features = self._extract_rgb_temporal_features(x)
        skeleton_features = self.skeleton_module(x, return_pose_info=False)
        
        if rgb_features.shape[1] != skeleton_features.shape[1]:
            rgb_features = F.interpolate(
                rgb_features.permute(0, 2, 1),
                size=skeleton_features.shape[1],
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)
        
        fused_features, _ = self.cross_attention_fusion(
            rgb_features,
            skeleton_features,
            return_aux_outputs=False
        )
        
        if return_all:
            return fused_features, rgb_features, skeleton_features
        
        return fused_features
    
    def get_num_params(self, breakdown: bool = False) -> Dict:
        if not breakdown:
            return sum(p.numel() for p in self.parameters())
        
        params = {
            'rgb_backbone': sum(p.numel() for p in self.rgb_backbone.parameters()),
            'skeleton_module': sum(p.numel() for p in self.skeleton_module.parameters()),
            'cross_attention': sum(p.numel() for p in self.cross_attention_fusion.parameters()),
            'classifier': sum(p.numel() for p in self.classifier.parameters()),
            'total': sum(p.numel() for p in self.parameters())
        }
        return params
    
    def train(self, mode: bool = True):
        super().train(mode)
        
        if self.freeze_pose_estimator:
            self.skeleton_module.pose_estimator.eval()
            for param in self.skeleton_module.pose_estimator.parameters():
                param.requires_grad = False
        
        return self


class EfficientSwinSkeletonFusion(nn.Module):
    def __init__(self,
                 num_classes: int = 101,
                 rgb_embed_dim: int = 48,
                 rgb_depths: List[int] = [1, 1, 3, 1],
                 rgb_num_heads: List[int] = [2, 4, 8, 16],
                 pose_width_mult: float = 0.5,
                 skeleton_hidden_dim: int = 128,
                 skeleton_output_dim: int = 256,
                 fusion_hidden_dim: int = 256,
                 fusion_num_cross_blocks: int = 1,
                 fusion_num_heads: int = 4,
                 classifier_dropout: float = 0.5):
        super().__init__()
        
        self.rgb_backbone = TemporalSwinTransformer(
            patch_size=(2, 4, 4),
            in_chans=3,
            embed_dim=rgb_embed_dim,
            depths=rgb_depths,
            num_heads=rgb_num_heads,
            window_size=(2, 7, 7),
            drop_rate=0.0,
            drop_path_rate=0.1
        )
        
        self.rgb_feature_dim = self.rgb_backbone.num_features
        
        self.skeleton_module = DualStreamSkeletonModule(
            in_channels=3,
            pose_width_mult=pose_width_mult,
            skeleton_hidden_dim=skeleton_hidden_dim,
            skeleton_output_dim=skeleton_output_dim,
            temporal_hidden_dim=skeleton_output_dim,
            temporal_output_dim=fusion_hidden_dim
        )
        
        self.rgb_temporal_pool = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten()
        )
        
        self.rgb_temporal_proj = nn.Sequential(
            nn.Linear(self.rgb_feature_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim)
        )
        
        self.cross_attention_fusion = CrossAttentionFusionModel(
            rgb_dim=fusion_hidden_dim,
            skeleton_dim=fusion_hidden_dim,
            hidden_dim=fusion_hidden_dim,
            num_cross_blocks=fusion_num_cross_blocks,
            num_heads=fusion_num_heads,
            mlp_ratio=2.0,
            fusion_hidden_dim=fusion_hidden_dim * 2,
            num_fusion_layers=1,
            output_dim=fusion_hidden_dim * 2,
            dropout=0.1
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(fusion_hidden_dim * 2, num_classes)
        )
    
    def _extract_rgb_temporal_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        
        if x.dim() == 5:
            if x.shape[1] == 3:
                pass
            elif x.shape[2] == 3:
                x = x.permute(0, 2, 1, 3, 4)
        
        spatial_features = self.rgb_backbone(x)
        
        B, C, T_p, H_p, W_p = spatial_features.shape
        
        temporal_features = spatial_features.mean(dim=(-1, -2))
        temporal_features = temporal_features.permute(0, 2, 1)
        
        temporal_features = self.rgb_temporal_proj(temporal_features)
        
        return temporal_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_features = self._extract_rgb_temporal_features(x)
        skeleton_features = self.skeleton_module(x, return_pose_info=False)
        
        if rgb_features.shape[1] != skeleton_features.shape[1]:
            rgb_features = F.interpolate(
                rgb_features.permute(0, 2, 1),
                size=skeleton_features.shape[1],
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)
        
        fused_features, _ = self.cross_attention_fusion(
            rgb_features,
            skeleton_features,
            return_aux_outputs=False
        )
        
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
