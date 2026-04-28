import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class DifferentialAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_relative_pos: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_channels = hidden_channels // num_heads
        self.use_relative_pos = use_relative_pos
        
        assert hidden_channels % num_heads == 0, "hidden_channels must be divisible by num_heads"
        
        self.conv_query = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.conv_key = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.conv_value = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        
        self.conv_diff = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_heads, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        self.conv_out = nn.Sequential(
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.zeros(1))
        
        if use_relative_pos:
            self.rel_h = nn.Parameter(torch.randn(1, num_heads, 1, 1, self.head_channels))
            self.rel_w = nn.Parameter(torch.randn(1, num_heads, 1, 1, self.head_channels))
    
    def forward(
        self,
        x_current: torch.Tensor,
        x_previous: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, C, H, W = x_current.shape
        
        diff = torch.cat([x_current, x_previous], dim=1)
        motion_attention = self.conv_diff(diff)
        
        Q = self.conv_query(x_current)
        K = self.conv_key(x_previous)
        V = self.conv_value(x_current)
        
        Q = Q.view(B, self.num_heads, self.head_channels, H, W)
        K = K.view(B, self.num_heads, self.head_channels, H, W)
        V = V.view(B, self.num_heads, self.head_channels, H, W)
        
        Q = Q.permute(0, 1, 3, 4, 2).contiguous()
        K = K.permute(0, 1, 3, 4, 2).contiguous()
        V = V.permute(0, 1, 3, 4, 2).contiguous()
        
        Q_flat = Q.view(B, self.num_heads, H * W, self.head_channels)
        K_flat = K.view(B, self.num_heads, H * W, self.head_channels)
        V_flat = V.view(B, self.num_heads, H * W, self.head_channels)
        
        attention = torch.matmul(Q_flat, K_flat.transpose(-1, -2))
        
        if self.use_relative_pos:
            q_h = Q[..., :self.head_channels // 2]
            q_w = Q[..., self.head_channels // 2:]
            
            rel_h = self.rel_h.expand(-1, -1, H, W, -1)
            rel_w = self.rel_w.expand(-1, -1, H, W, -1)
            
            rel_logits_h = torch.matmul(q_h, rel_h.transpose(-1, -2))
            rel_logits_w = torch.matmul(q_w, rel_w.transpose(-1, -2))
            
            rel_logits = rel_logits_h + rel_logits_w
            rel_logits = rel_logits.view(B, self.num_heads, H * W, H * W)
            attention = attention + rel_logits
        
        attention = attention / (self.head_channels ** 0.5)
        
        motion_attention_flat = motion_attention.view(B, self.num_heads, 1, H * W)
        attention = attention * motion_attention_flat
        
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)
        
        out = torch.matmul(attention, V_flat)
        out = out.view(B, self.num_heads, H, W, self.head_channels)
        out = out.permute(0, 1, 4, 2, 3).contiguous()
        out = out.view(B, self.hidden_channels, H, W)
        
        out = self.conv_out(out)
        
        out = self.gamma * out + x_current
        
        if return_attention:
            return out, attention
        return out, None


class TemporalDifferentialBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(in_channels)
        self.diff_attn = DifferentialAttention(
            in_channels, hidden_channels, kernel_size, num_heads, dropout
        )
        
        self.norm2 = nn.LayerNorm(in_channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels * 2, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels * 2, in_channels, kernel_size=1),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x_current: torch.Tensor,
        x_previous: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, C, H, W = x_current.shape
        
        x_current_norm = self.norm1(x_current.view(B, C, H * W).permute(0, 2, 1))
        x_current_norm = x_current_norm.permute(0, 2, 1).view(B, C, H, W)
        
        x_previous_norm = self.norm1(x_previous.view(B, C, H * W).permute(0, 2, 1))
        x_previous_norm = x_previous_norm.permute(0, 2, 1).view(B, C, H, W)
        
        attn_out, attention = self.diff_attn(x_current_norm, x_previous_norm, return_attention)
        x = x_current + attn_out
        
        x_norm = self.norm2(x.view(B, C, H * W).permute(0, 2, 1))
        x_norm = x_norm.permute(0, 2, 1).view(B, C, H, W)
        
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out
        
        return x, attention


class ChannelTemporalReorganization(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_groups: int = 4,
        slow_kernel_sizes: List[int] = [3, 5, 7],
        fast_kernel_size: int = 1,
        reduction: int = 4
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.group_channels = in_channels // num_groups
        
        assert in_channels % num_groups == 0, "in_channels must be divisible by num_groups"
        
        self.slow_convs = nn.ModuleList()
        for k in slow_kernel_sizes:
            padding = k // 2
            self.slow_convs.append(nn.Sequential(
                nn.Conv3d(
                    self.group_channels, self.group_channels // reduction,
                    kernel_size=(k, 1, 1), padding=(padding, 0, 0),
                    groups=self.group_channels // reduction,
                    bias=False
                ),
                nn.BatchNorm3d(self.group_channels // reduction),
                nn.ReLU(inplace=True)
            ))
        
        self.fast_conv = nn.Sequential(
            nn.Conv3d(
                self.group_channels, self.group_channels // reduction,
                kernel_size=(fast_kernel_size, 1, 1), padding=(0, 0, 0),
                bias=False
            ),
            nn.BatchNorm3d(self.group_channels // reduction),
            nn.ReLU(inplace=True)
        )
        
        total_out_channels = (len(slow_kernel_sizes) + 1) * (self.group_channels // reduction)
        self.fusion = nn.Sequential(
            nn.Conv3d(total_out_channels, self.group_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(self.group_channels),
            nn.Sigmoid()
        )
        
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        
        groups = torch.split(x, self.group_channels, dim=1)
        
        enhanced_groups = []
        for i, group in enumerate(groups):
            slow_outputs = []
            for slow_conv in self.slow_convs:
                slow_out = slow_conv(group)
                slow_outputs.append(slow_out)
            
            fast_out = self.fast_conv(group)
            
            all_features = torch.cat(slow_outputs + [fast_out], dim=1)
            
            gate = self.fusion(all_features)
            
            enhanced_group = group * gate
            enhanced_groups.append(enhanced_group)
        
        out = torch.cat(enhanced_groups, dim=1)
        
        out = self.gamma * out + x
        
        return out


class MultiScaleTemporalConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: List[int] = [3, 5, 7],
        temporal_only: bool = True
    ):
        super().__init__()
        
        self.branches = nn.ModuleList()
        
        for k in kernel_sizes:
            if temporal_only:
                conv = nn.Conv3d(
                    in_channels, out_channels // len(kernel_sizes),
                    kernel_size=(k, 1, 1), padding=(k // 2, 0, 0),
                    bias=False
                )
            else:
                conv = nn.Conv3d(
                    in_channels, out_channels // len(kernel_sizes),
                    kernel_size=k, padding=k // 2,
                    bias=False
                )
            
            self.branches.append(nn.Sequential(
                conv,
                nn.BatchNorm3d(out_channels // len(kernel_sizes)),
                nn.ReLU(inplace=True)
            ))
        
        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        out = torch.cat(branch_outputs, dim=1)
        out = self.fusion(out)
        return out


class DifferentialAttentionModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_classes: int = 101,
        num_heads: int = 8,
        num_diff_blocks: int = 3,
        dropout: float = 0.5,
        use_ctr: bool = True,
        ctr_num_groups: int = 4
    ):
        super().__init__()
        
        self.use_ctr = use_ctr
        
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=(1, 5, 5), padding=(0, 2, 2), bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )
        
        self.layer1 = self._make_layer(base_channels, base_channels * 2, 1)
        self.layer2 = self._make_layer(base_channels * 2, base_channels * 4, 1)
        self.layer3 = self._make_layer(base_channels * 4, base_channels * 8, 1)
        
        self.diff_blocks = nn.ModuleList()
        for _ in range(num_diff_blocks):
            self.diff_blocks.append(TemporalDifferentialBlock(
                base_channels * 8, base_channels * 4, num_heads=num_heads, dropout=0.1
            ))
        
        if use_ctr:
            self.ctr = ChannelTemporalReorganization(
                base_channels * 8, num_groups=ctr_num_groups
            )
        
        self.mstc = MultiScaleTemporalConv(
            base_channels * 8, base_channels * 8, kernel_sizes=[3, 5, 7]
        )
        
        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base_channels * 8, num_classes)
        
        self._init_weights()
    
    def _make_layer(self, in_channels: int, out_channels: int, num_blocks: int) -> nn.Sequential:
        layers = []
        
        layers.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        ))
        
        for _ in range(num_blocks - 1):
            layers.append(nn.Sequential(
                nn.Conv3d(out_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d) or isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5 and x.shape[1] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        
        B, T, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        if self.use_ctr:
            x = self.ctr(x)
        
        x = self.mstc(x)
        
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        
        for diff_block in self.diff_blocks:
            x_processed = []
            for t in range(T):
                if t == 0:
                    x_t, _ = diff_block(x[:, t], x[:, t])
                else:
                    x_t, _ = diff_block(x[:, t], x[:, t-1])
                x_processed.append(x_t)
            x = torch.stack(x_processed, dim=1)
        
        x = x.permute(0, 2, 1, 3, 4)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5 and x.shape[1] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        
        B, T, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        if self.use_ctr:
            x = self.ctr(x)
        
        x = self.mstc(x)
        
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        
        for diff_block in self.diff_blocks:
            x_processed = []
            for t in range(T):
                if t == 0:
                    x_t, _ = diff_block(x[:, t], x[:, t])
                else:
                    x_t, _ = diff_block(x[:, t], x[:, t-1])
                x_processed.append(x_t)
            x = torch.stack(x_processed, dim=1)
        
        x = x.permute(0, 2, 1, 3, 4)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        
        return x