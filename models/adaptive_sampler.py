import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List, Dict
import numpy as np
from collections import deque


class MotionComplexityEstimator(nn.Module):
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64):
        super().__init__()
        
        self.frame_diff_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        
        self.motion_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.complexity_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, frame1: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        diff = torch.cat([frame1, frame2], dim=1)
        
        features = self.frame_diff_conv(diff)
        pooled = self.motion_pool(features)
        complexity = self.complexity_predictor(pooled)
        
        return complexity


class LightweightMotionEstimator(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        
        self.in_channels = in_channels
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels * 2, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        
        self.motion_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x1, x2], dim=1)
        x = self.encoder(x)
        motion_score = self.motion_head(x)
        return motion_score


class AdaptiveFrameSampler(nn.Module):
    def __init__(self,
                 target_clip_len: int = 16,
                 max_frame_interval: int = 4,
                 min_frame_interval: int = 1,
                 complexity_threshold: float = 0.3,
                 use_learned_estimator: bool = True,
                 pretrained_estimator: bool = False):
        super().__init__()
        
        self.target_clip_len = target_clip_len
        self.max_frame_interval = max_frame_interval
        self.min_frame_interval = min_frame_interval
        self.complexity_threshold = complexity_threshold
        self.use_learned_estimator = use_learned_estimator
        
        if use_learned_estimator:
            self.motion_estimator = LightweightMotionEstimator(in_channels=3)
        else:
            self.motion_estimator = None
        
        self._statistics = {
            'total_frames_processed': 0,
            'total_frames_sampled': 0,
            'high_complexity_frames': 0,
            'low_complexity_frames': 0
        }
    
    def reset_statistics(self):
        self._statistics = {
            'total_frames_processed': 0,
            'total_frames_sampled': 0,
            'high_complexity_frames': 0,
            'low_complexity_frames': 0
        }
    
    def get_statistics(self):
        stats = self._statistics.copy()
        if stats['total_frames_processed'] > 0:
            stats['sampling_ratio'] = stats['total_frames_sampled'] / stats['total_frames_processed']
        return stats
    
    def compute_frame_difference(self, frame1: torch.Tensor, frame2: torch.Tensor) -> float:
        if frame1.dim() == 4:
            frame1 = frame1.mean(dim=0)
            frame2 = frame2.mean(dim=0)
        
        diff = torch.abs(frame1 - frame2)
        diff_score = torch.mean(diff).item()
        
        diff_score = min(1.0, diff_score / 0.5)
        
        return diff_score
    
    @torch.no_grad()
    def estimate_motion_complexity(self, frame1: torch.Tensor, frame2: torch.Tensor) -> float:
        if self.use_learned_estimator and self.motion_estimator is not None:
            if frame1.dim() == 3:
                frame1 = frame1.unsqueeze(0)
                frame2 = frame2.unsqueeze(0)
            
            self.motion_estimator.eval()
            complexity = self.motion_estimator(frame1, frame2)
            return complexity.item()
        else:
            return self.compute_frame_difference(frame1, frame2)
    
    def sample_frames(self, 
                      frames: torch.Tensor,
                      return_complexities: bool = False) -> Tuple[torch.Tensor, List[int], Optional[List[float]]]:
        B, T, C, H, W = frames.shape
        
        if B != 1:
            raise ValueError(f"AdaptiveFrameSampler expects batch size 1, got {B}")
        
        frames = frames.squeeze(0)
        
        if T <= self.target_clip_len:
            sampled_indices = list(range(T))
            while len(sampled_indices) < self.target_clip_len:
                sampled_indices.append(sampled_indices[-1])
            sampled_indices = sampled_indices[:self.target_clip_len]
            
            self._statistics['total_frames_processed'] += T
            self._statistics['total_frames_sampled'] += len(sampled_indices)
            
            sampled_frames = frames[sampled_indices].unsqueeze(0)
            return sampled_frames, sampled_indices, None
        
        complexities = []
        for i in range(T - 1):
            complexity = self.estimate_motion_complexity(frames[i], frames[i + 1])
            complexities.append(complexity)
        
        self._statistics['total_frames_processed'] += T
        self._statistics['high_complexity_frames'] += sum(1 for c in complexities if c > self.complexity_threshold)
        self._statistics['low_complexity_frames'] += sum(1 for c in complexities if c <= self.complexity_threshold)
        
        sampled_indices = self._adaptive_sample(T, complexities)
        
        while len(sampled_indices) < self.target_clip_len:
            sampled_indices.append(sampled_indices[-1])
        sampled_indices = sampled_indices[:self.target_clip_len]
        
        sampled_indices = sorted(sampled_indices)
        
        self._statistics['total_frames_sampled'] += len(sampled_indices)
        
        sampled_frames = frames[sampled_indices].unsqueeze(0)
        
        if return_complexities:
            return sampled_frames, sampled_indices, complexities
        
        return sampled_frames, sampled_indices, None
    
    def _adaptive_sample(self, total_frames: int, complexities: List[float]) -> List[int]:
        if not complexities:
            indices = list(range(0, total_frames, max(1, total_frames // self.target_clip_len)))
            return indices
        
        high_complexity_regions = []
        for i, c in enumerate(complexities):
            if c > self.complexity_threshold:
                high_complexity_regions.append((i, i + 1))
        
        merged_regions = []
        if high_complexity_regions:
            current_start, current_end = high_complexity_regions[0]
            for start, end in high_complexity_regions[1:]:
                if start - current_end <= 1:
                    current_end = end
                else:
                    merged_regions.append((current_start, current_end))
                    current_start, current_end = start, end
            merged_regions.append((current_start, current_end))
        
        sampled_indices = set()
        
        for start, end in merged_regions:
            center = (start + end) // 2
            for offset in [-1, 0, 1]:
                idx = center + offset
                if 0 <= idx < total_frames:
                    sampled_indices.add(idx)
        
        remaining_slots = max(0, self.target_clip_len - len(sampled_indices))
        
        if remaining_slots > 0:
            low_complexity_indices = [i for i in range(total_frames) if i not in sampled_indices]
            
            step = max(1, len(low_complexity_indices) // remaining_slots)
            for i in range(0, len(low_complexity_indices), step):
                if len(sampled_indices) >= self.target_clip_len:
                    break
                sampled_indices.add(low_complexity_indices[i])
        
        sampled_list = sorted(sampled_indices)
        
        return sampled_list
    
    def forward(self, 
                frames: torch.Tensor,
                return_indices: bool = False,
                return_complexities: bool = False) -> Tuple[torch.Tensor, ...]:
        result = self.sample_frames(frames, return_complexities=return_complexities)
        
        sampled_frames = result[0]
        sampled_indices = result[1]
        complexities = result[2]
        
        output = [sampled_frames]
        
        if return_indices:
            output.append(sampled_indices)
        if return_complexities:
            output.append(complexities)
        
        if len(output) == 1:
            return output[0]
        return tuple(output)


class AdaptiveSamplingDataLoaderWrapper:
    def __init__(self,
                 base_loader: torch.utils.data.DataLoader,
                 sampler: AdaptiveFrameSampler,
                 target_clip_len: int = 16,
                 device: Optional[torch.device] = None):
        self.base_loader = base_loader
        self.sampler = sampler
        self.target_clip_len = target_clip_len
        self.device = device
        
        self.batch_count = 0
    
    def __iter__(self):
        for batch in self.base_loader:
            if isinstance(batch, (list, tuple)):
                clips, labels = batch
            else:
                clips = batch
                labels = None
            
            B, T, C, H, W = clips.shape
            
            sampled_clips = []
            all_indices = []
            
            for i in range(B):
                single_clip = clips[i:i+1]
                
                if self.device is not None:
                    single_clip = single_clip.to(self.device)
                
                sampled_clip, indices = self.sampler(single_clip, return_indices=True)
                
                sampled_clips.append(sampled_clip.cpu() if self.device is not None else sampled_clip)
                all_indices.append(indices)
            
            sampled_clips = torch.cat(sampled_clips, dim=0)
            
            self.batch_count += 1
            
            if labels is not None:
                yield sampled_clips, labels
            else:
                yield sampled_clips
    
    def __len__(self):
        return len(self.base_loader)
    
    def get_statistics(self):
        stats = self.sampler.get_statistics()
        stats['batches_processed'] = self.batch_count
        return stats
    
    def reset_statistics(self):
        self.sampler.reset_statistics()
        self.batch_count = 0
