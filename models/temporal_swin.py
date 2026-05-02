import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


def window_partition(x, window_size):
    B, T, H, W, C = x.shape
    
    pad_t = (window_size[0] - T % window_size[0]) % window_size[0]
    pad_h = (window_size[1] - H % window_size[1]) % window_size[1]
    pad_w = (window_size[2] - W % window_size[2]) % window_size[2]
    
    if pad_t > 0 or pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_t, 0, 0))
    
    T_pad = T + pad_t
    H_pad = H + pad_h
    W_pad = W + pad_w
    
    x = x.view(
        B,
        T_pad // window_size[0], window_size[0],
        H_pad // window_size[1], window_size[1],
        W_pad // window_size[2], window_size[2],
        C
    )
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = x.view(-1, window_size[0] * window_size[1] * window_size[2], C)
    
    return windows, (pad_t, pad_h, pad_w)


def window_reverse(windows, window_size, B, T, H, W, pad_info=(0, 0, 0)):
    pad_t, pad_h, pad_w = pad_info
    
    T_pad = T + pad_t
    H_pad = H + pad_h
    W_pad = W + pad_w
    
    x = windows.view(
        B,
        T_pad // window_size[0],
        H_pad // window_size[1],
        W_pad // window_size[2],
        window_size[0],
        window_size[1],
        window_size[2],
        -1
    )
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.view(B, T_pad, H_pad, W_pad, -1)
    
    if pad_t > 0 or pad_h > 0 or pad_w > 0:
        x = x[:, :T, :H, :W, :]
    
    return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def create_relative_position_index(window_size):
    coords_t = torch.arange(window_size[0])
    coords_h = torch.arange(window_size[1])
    coords_w = torch.arange(window_size[2])
    coords = torch.stack(torch.meshgrid(coords_t, coords_h, coords_w, indexing='ij'))
    coords_flatten = torch.flatten(coords, 1)
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
    relative_coords = relative_coords.permute(1, 2, 0).contiguous()
    
    relative_coords[:, :, 0] += window_size[0] - 1
    relative_coords[:, :, 1] += window_size[1] - 1
    relative_coords[:, :, 2] += window_size[2] - 1
    
    relative_coords[:, :, 0] *= (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
    relative_coords[:, :, 1] *= (2 * window_size[2] - 1)
    relative_position_index = relative_coords.sum(-1)
    
    return relative_position_index


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads)
        )
        
        relative_position_index = create_relative_position_index(window_size)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class PatchEmbed3D(nn.Module):
    def __init__(self, patch_size=(2, 4, 4), in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        _, _, T, H, W = x.size()
        
        if W % self.patch_size[2] != 0:
            x = F.pad(x, (0, self.patch_size[2] - W % self.patch_size[2]))
        if H % self.patch_size[1] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - H % self.patch_size[1]))
        if T % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - T % self.patch_size[0]))

        x = self.proj(x)
        _, _, Tp, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)
        
        if self.norm is not None:
            x = self.norm(x)
        
        x = x.transpose(1, 2).view(-1, self.embed_dim, Tp, Hp, Wp)
        return x


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads, window_size=(2, 7, 7), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        assert 0 <= self.shift_size[0] < self.window_size[0], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[1] < self.window_size[1], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[2] < self.window_size[2], "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask_matrix=None):
        B, T, H, W, C = x.shape
        window_size = self.window_size
        shift_size = self.shift_size
        
        shortcut = x
        x = self.norm1(x)

        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_windows, pad_info = window_partition(shifted_x, window_size)

        attn_windows = self.attn(x_windows, mask=attn_mask)

        shifted_x = window_reverse(attn_windows, window_size, B, T, H, W, pad_info)

        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=shift_size, dims=(1, 2, 3))
        else:
            x = shifted_x

        x = shortcut + self.drop_path(x)

        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchMerging3D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm, use_temporal_downsample=False):
        super().__init__()
        self.dim = dim
        self.use_temporal_downsample = use_temporal_downsample
        
        if use_temporal_downsample:
            self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(8 * dim)
        else:
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, T, H, W, C = x.shape
        
        if self.use_temporal_downsample:
            pad_t = 0 if T % 2 == 0 else 1
            pad_h = 0 if H % 2 == 0 else 1
            pad_w = 0 if W % 2 == 0 else 1
            
            if pad_t > 0 or pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_t, 0, 0))
                T = T + pad_t
                H = H + pad_h
                W = W + pad_w
            
            x00 = x[:, 0::2, 0::2, 0::2, :]
            x01 = x[:, 0::2, 0::2, 1::2, :]
            x02 = x[:, 0::2, 1::2, 0::2, :]
            x03 = x[:, 0::2, 1::2, 1::2, :]
            x10 = x[:, 1::2, 0::2, 0::2, :]
            x11 = x[:, 1::2, 0::2, 1::2, :]
            x12 = x[:, 1::2, 1::2, 0::2, :]
            x13 = x[:, 1::2, 1::2, 1::2, :]
            
            x = torch.cat([x00, x01, x02, x03, x10, x11, x12, x13], -1)
        else:
            pad_h = 0 if H % 2 == 0 else 1
            pad_w = 0 if W % 2 == 0 else 1

            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, 0, 0, 0))
                H = H + pad_h
                W = W + pad_w

            x0 = x[:, :, 0::2, 0::2, :]
            x1 = x[:, :, 0::2, 1::2, :]
            x2 = x[:, :, 1::2, 0::2, :]
            x3 = x[:, :, 1::2, 1::2, :]

            x = torch.cat([x0, x1, x2, x3], -1)

        x = self.norm(x)
        x = self.reduction(x)

        return x


class TemporalPatchMerging(PatchMerging3D):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__(dim, norm_layer, use_temporal_downsample=True)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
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


class BasicLayer3D(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=(2, 7, 7),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.window_size = window_size
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(0, 0, 0) if (i % 2 == 0) else (window_size[0] // 2, window_size[1] // 2, window_size[2] // 2),
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer
            )
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        
        if self.downsample is not None:
            x_down = self.downsample(x)
            return x, x_down
        else:
            return x, x


class TemporalSwinTransformer(nn.Module):
    def __init__(self,
                 patch_size=(2, 4, 4),
                 in_chans=3,
                 embed_dim=96,
                 depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24],
                 window_size=(2, 7, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 use_checkpoint=False,
                 frozen_stages=-1,
                 temporal_downsample_layers: Tuple[int, ...] = (1, 2)):
        super().__init__()

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.frozen_stages = frozen_stages
        self.temporal_downsample_layers = temporal_downsample_layers

        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            use_temporal_downsample = i_layer in temporal_downsample_layers
            
            if use_temporal_downsample:
                downsample_cls = TemporalPatchMerging if (i_layer < self.num_layers - 1) else None
            else:
                downsample_cls = PatchMerging3D if (i_layer < self.num_layers - 1) else None
            
            layer = BasicLayer3D(
                dim=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=downsample_cls,
                use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))

        self.norm = norm_layer(self.num_features)

        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 1:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages):
                m = self.layers[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(self, x):
        if x.dim() == 5:
            if x.shape[1] == 3:
                pass
            elif x.shape[2] == 3:
                x = x.permute(0, 2, 1, 3, 4)
            else:
                raise ValueError(f"Unexpected input shape: {x.shape}")
        
        x = self.patch_embed(x)
        
        x = x.permute(0, 2, 3, 4, 1)
        
        x = self.pos_drop(x)
        
        for i, layer in enumerate(self.layers):
            _, x = layer(x)
        
        x = self.norm(x)
        
        x = x.permute(0, 4, 1, 2, 3)
        
        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class TemporalSwinClassifier(nn.Module):
    def __init__(self,
                 num_classes=101,
                 patch_size=(2, 4, 4),
                 in_chans=3,
                 embed_dim=96,
                 depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24],
                 window_size=(2, 7, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 dropout=0.5):
        super().__init__()

        self.backbone = TemporalSwinTransformer(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            patch_norm=patch_norm
        )

        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        if x.dim() == 5:
            if x.shape[1] == 3:
                pass
            elif x.shape[2] == 3:
                x = x.permute(0, 2, 1, 3, 4)
        
        x = self.backbone(x)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x

    def get_features(self, x):
        if x.dim() == 5:
            if x.shape[1] == 3:
                pass
            elif x.shape[2] == 3:
                x = x.permute(0, 2, 1, 3, 4)
        
        x = self.backbone(x)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        
        return x
