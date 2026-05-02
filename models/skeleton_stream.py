import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import numpy as np


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class LightweightPoseEstimator(nn.Module):
    NUM_KEYPOINTS = 17
    KEYPOINT_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    SKELETON_EDGES = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 6), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    def __init__(self, in_channels: int = 3, width_mult: float = 1.0, 
                 heatmap_size: Tuple[int, int] = (56, 56)):
        super().__init__()
        
        self.heatmap_size = heatmap_size
        self.num_keypoints = self.NUM_KEYPOINTS
        
        input_channel = int(32 * width_mult)
        last_channel = int(1280 * width_mult)
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
            
            InvertedResidual(input_channel, int(16 * width_mult), 1, 1),
            InvertedResidual(int(16 * width_mult), int(24 * width_mult), 2, 6),
            InvertedResidual(int(24 * width_mult), int(24 * width_mult), 1, 6),
            InvertedResidual(int(24 * width_mult), int(32 * width_mult), 2, 6),
            InvertedResidual(int(32 * width_mult), int(32 * width_mult), 1, 6),
            InvertedResidual(int(32 * width_mult), int(32 * width_mult), 1, 6),
            InvertedResidual(int(32 * width_mult), int(64 * width_mult), 2, 6),
            InvertedResidual(int(64 * width_mult), int(64 * width_mult), 1, 6),
            InvertedResidual(int(64 * width_mult), int(64 * width_mult), 1, 6),
            InvertedResidual(int(64 * width_mult), int(64 * width_mult), 1, 6),
            InvertedResidual(int(64 * width_mult), int(96 * width_mult), 1, 6),
            InvertedResidual(int(96 * width_mult), int(96 * width_mult), 1, 6),
            InvertedResidual(int(96 * width_mult), int(96 * width_mult), 1, 6),
        )
        
        self.feature_channels = int(96 * width_mult)
        
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(self.feature_channels, self.feature_channels // 2, 3, 1, 1),
            nn.BatchNorm2d(self.feature_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.feature_channels // 2, self.num_keypoints, 1, 1, 0),
            nn.Sigmoid()
        )
        
        self.offset_head = nn.Sequential(
            nn.Conv2d(self.feature_channels, self.feature_channels // 2, 3, 1, 1),
            nn.BatchNorm2d(self.feature_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.feature_channels // 2, self.num_keypoints * 2, 1, 1, 0),
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(x)
        
        heatmaps = self.heatmap_head(features)
        offsets = self.offset_head(features)
        
        keypoints, confidence = self._decode_keypoints(heatmaps, offsets)
        
        return keypoints, confidence, heatmaps
    
    def _decode_keypoints(self, heatmaps: torch.Tensor, offsets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = heatmaps.shape
        
        heatmaps_flat = heatmaps.view(B, C, -1)
        max_indices = torch.argmax(heatmaps_flat, dim=2)
        
        y = max_indices // W
        x = max_indices % W
        
        confidence = torch.gather(heatmaps_flat, 2, max_indices.unsqueeze(2)).squeeze(2)
        
        offsets = offsets.view(B, C, 2, H, W)
        offset_x = offsets[:, :, 0, :, :].view(B, C, -1)
        offset_y = offsets[:, :, 1, :, :].view(B, C, -1)
        
        delta_x = torch.gather(offset_x, 2, max_indices.unsqueeze(2)).squeeze(2)
        delta_y = torch.gather(offset_y, 2, max_indices.unsqueeze(2)).squeeze(2)
        
        x = x.float() + delta_x
        y = y.float() + delta_y
        
        x = x / W
        y = y / H
        
        keypoints = torch.stack([x, y], dim=2)
        
        return keypoints, confidence


class SkeletonFeatureExtractor(nn.Module):
    def __init__(self, num_keypoints: int = 17, hidden_dim: int = 256, 
                 output_dim: int = 512, num_layers: int = 2):
        super().__init__()
        
        self.num_keypoints = num_keypoints
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.keypoint_embed = nn.Linear(2 + 1, hidden_dim)
        
        self.pos_encoding = nn.Parameter(torch.randn(1, num_keypoints, hidden_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, output_dim)
        )
        
        self.edge_embed = nn.Parameter(torch.randn(len(LightweightPoseEstimator.SKELETON_EDGES), hidden_dim))
    
    def forward(self, keypoints: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        B, T, K, _ = keypoints.shape
        
        x = torch.cat([keypoints, confidence.unsqueeze(-1)], dim=-1)
        
        x = self.keypoint_embed(x)
        
        x = x + self.pos_encoding.unsqueeze(0)
        
        x = x.view(B * T, K, -1)
        x = self.transformer_encoder(x)
        
        x = x.view(B, T, K, -1)
        x = torch.mean(x, dim=2)
        
        x = self.fc(x)
        
        return x


class TemporalSkeletonEncoder(nn.Module):
    def __init__(self, input_dim: int = 512, hidden_dim: int = 512, 
                 output_dim: int = 512, num_layers: int = 2):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.conv1x1 = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=2, dilation=2, groups=hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        
        x = self.conv1x1(x)
        
        residual = x
        x = self.temporal_conv(x)
        x = x + residual
        
        x = x.permute(0, 2, 1)
        
        x = self.transformer(x)
        
        x = self.fc(x)
        
        return x


class DualStreamSkeletonModule(nn.Module):
    def __init__(self, 
                 in_channels: int = 3,
                 pose_width_mult: float = 1.0,
                 skeleton_hidden_dim: int = 256,
                 skeleton_output_dim: int = 512,
                 temporal_hidden_dim: int = 512,
                 temporal_output_dim: int = 512):
        super().__init__()
        
        self.pose_estimator = LightweightPoseEstimator(
            in_channels=in_channels,
            width_mult=pose_width_mult
        )
        
        self.skeleton_extractor = SkeletonFeatureExtractor(
            num_keypoints=LightweightPoseEstimator.NUM_KEYPOINTS,
            hidden_dim=skeleton_hidden_dim,
            output_dim=skeleton_output_dim
        )
        
        self.temporal_encoder = TemporalSkeletonEncoder(
            input_dim=skeleton_output_dim,
            hidden_dim=temporal_hidden_dim,
            output_dim=temporal_output_dim
        )
    
    def forward(self, x: torch.Tensor, return_pose_info: bool = False):
        B, T, C, H, W = x.shape
        
        x_flat = x.view(B * T, C, H, W)
        
        keypoints, confidence, heatmaps = self.pose_estimator(x_flat)
        
        keypoints = keypoints.view(B, T, -1, 2)
        confidence = confidence.view(B, T, -1)
        
        skeleton_features = self.skeleton_extractor(keypoints, confidence)
        
        temporal_features = self.temporal_encoder(skeleton_features)
        
        if return_pose_info:
            return temporal_features, {
                'keypoints': keypoints,
                'confidence': confidence,
                'heatmaps': heatmaps
            }
        
        return temporal_features
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class KeyframeAwareSkeletonModule(nn.Module):
    def __init__(self, 
                 in_channels: int = 3,
                 pose_width_mult: float = 1.0,
                 skeleton_hidden_dim: int = 256,
                 skeleton_output_dim: int = 512,
                 temporal_hidden_dim: int = 512,
                 temporal_output_dim: int = 512,
                 motion_threshold: float = 0.15,
                 min_keyframe_interval: int = 2,
                 use_learned_motion: bool = False):
        super().__init__()
        
        self.motion_threshold = motion_threshold
        self.min_keyframe_interval = min_keyframe_interval
        self.use_learned_motion = use_learned_motion
        
        self.pose_estimator = LightweightPoseEstimator(
            in_channels=in_channels,
            width_mult=pose_width_mult
        )
        
        self.skeleton_extractor = SkeletonFeatureExtractor(
            num_keypoints=LightweightPoseEstimator.NUM_KEYPOINTS,
            hidden_dim=skeleton_hidden_dim,
            output_dim=skeleton_output_dim
        )
        
        self.temporal_encoder = TemporalSkeletonEncoder(
            input_dim=skeleton_output_dim,
            hidden_dim=temporal_hidden_dim,
            output_dim=temporal_output_dim
        )
        
        if use_learned_motion:
            self.motion_estimator = nn.Sequential(
                nn.Conv2d(in_channels * 2, 16, 3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
        else:
            self.motion_estimator = None
        
        self._statistics = {
            'total_frames': 0,
            'keyframes': 0,
            'skipped_frames': 0
        }
    
    def reset_statistics(self):
        self._statistics = {
            'total_frames': 0,
            'keyframes': 0,
            'skipped_frames': 0
        }
    
    def get_statistics(self):
        stats = self._statistics.copy()
        if stats['total_frames'] > 0:
            stats['keyframe_ratio'] = stats['keyframes'] / stats['total_frames']
        return stats
    
    @torch.no_grad()
    def _estimate_motion(self, frame1: torch.Tensor, frame2: torch.Tensor) -> float:
        if self.use_learned_motion and self.motion_estimator is not None:
            self.motion_estimator.eval()
            x = torch.cat([frame1.unsqueeze(0), frame2.unsqueeze(0)], dim=1)
            motion = self.motion_estimator(x)
            return motion.item()
        else:
            diff = torch.abs(frame1 - frame2)
            motion_score = torch.mean(diff).item()
            return min(1.0, motion_score / 0.3)
    
    @torch.no_grad()
    def _select_keyframes(self, frames: torch.Tensor) -> List[int]:
        B, T, C, H, W = frames.shape
        if B != 1:
            raise ValueError(f"KeyframeAwareSkeletonModule expects batch size 1, got {B}")
        
        frames = frames.squeeze(0)
        
        keyframe_indices = [0]
        last_keyframe_idx = 0
        
        for i in range(1, T):
            if i - last_keyframe_idx < self.min_keyframe_interval:
                continue
            
            motion = self._estimate_motion(frames[last_keyframe_idx], frames[i])
            
            if motion > self.motion_threshold:
                keyframe_indices.append(i)
                last_keyframe_idx = i
        
        if keyframe_indices[-1] != T - 1:
            keyframe_indices.append(T - 1)
        
        return keyframe_indices
    
    def _interpolate_keypoints(self, 
                                keyframe_indices: List[int],
                                keyframe_keypoints: torch.Tensor,
                                keyframe_confidence: torch.Tensor,
                                total_frames: int) -> Tuple[torch.Tensor, torch.Tensor]:
        T = total_frames
        K = keyframe_keypoints.shape[1]
        
        all_keypoints = torch.zeros(T, K, 2, device=keyframe_keypoints.device)
        all_confidence = torch.zeros(T, K, device=keyframe_keypoints.device)
        
        for idx, key_idx in enumerate(keyframe_indices):
            all_keypoints[key_idx] = keyframe_keypoints[idx]
            all_confidence[key_idx] = keyframe_confidence[idx]
        
        for i in range(len(keyframe_indices) - 1):
            start_idx = keyframe_indices[i]
            end_idx = keyframe_indices[i + 1]
            
            if end_idx - start_idx <= 1:
                continue
            
            start_kp = keyframe_keypoints[i]
            end_kp = keyframe_keypoints[i + 1]
            start_conf = keyframe_confidence[i]
            end_conf = keyframe_confidence[i + 1]
            
            for j in range(start_idx + 1, end_idx):
                alpha = (j - start_idx) / (end_idx - start_idx)
                all_keypoints[j] = (1 - alpha) * start_kp + alpha * end_kp
                all_confidence[j] = (1 - alpha) * start_conf + alpha * end_conf
        
        return all_keypoints, all_confidence
    
    def forward(self, x: torch.Tensor, return_pose_info: bool = False, 
                return_keyframe_info: bool = False):
        B, T, C, H, W = x.shape
        
        self._statistics['total_frames'] += T
        
        if T <= 2:
            keyframe_indices = list(range(T))
        else:
            keyframe_indices = self._select_keyframes(x)
        
        self._statistics['keyframes'] += len(keyframe_indices)
        self._statistics['skipped_frames'] += (T - len(keyframe_indices))
        
        keyframes = x[:, keyframe_indices]
        B_kf, T_kf, C_kf, H_kf, W_kf = keyframes.shape
        
        keyframes_flat = keyframes.view(B_kf * T_kf, C_kf, H_kf, W_kf)
        
        keypoints_kf, confidence_kf, heatmaps_kf = self.pose_estimator(keyframes_flat)
        
        keypoints_kf = keypoints_kf.view(B_kf, T_kf, -1, 2)
        confidence_kf = confidence_kf.view(B_kf, T_kf, -1)
        
        if T == T_kf:
            all_keypoints = keypoints_kf
            all_confidence = confidence_kf
        else:
            all_keypoints_list = []
            all_confidence_list = []
            
            for b in range(B):
                kp_b, conf_b = self._interpolate_keypoints(
                    keyframe_indices,
                    keypoints_kf[b],
                    confidence_kf[b],
                    T
                )
                all_keypoints_list.append(kp_b)
                all_confidence_list.append(conf_b)
            
            all_keypoints = torch.stack(all_keypoints_list, dim=0)
            all_confidence = torch.stack(all_confidence_list, dim=0)
        
        skeleton_features = self.skeleton_extractor(all_keypoints, all_confidence)
        
        temporal_features = self.temporal_encoder(skeleton_features)
        
        output = [temporal_features]
        
        if return_pose_info:
            pose_info = {
                'keypoints': all_keypoints,
                'confidence': all_confidence,
            }
            output.append(pose_info)
        
        if return_keyframe_info:
            keyframe_info = {
                'keyframe_indices': keyframe_indices,
                'num_keyframes': len(keyframe_indices),
                'total_frames': T,
            }
            if len(output) == 1:
                output.append(keyframe_info)
            else:
                output[1].update(keyframe_info)
        
        if len(output) == 1:
            return output[0]
        return tuple(output)
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())
