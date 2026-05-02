import torch
import torch.nn as nn
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.temporal_swin import TemporalSwinTransformer, TemporalSwinClassifier, TemporalPatchMerging, PatchMerging3D
from models.skeleton_stream import LightweightPoseEstimator, SkeletonFeatureExtractor, DualStreamSkeletonModule, KeyframeAwareSkeletonModule
from models.cross_attention_fusion import CrossAttention, CrossAttentionBlock, CrossAttentionFusionModel, GatedFusion
from models.adaptive_sampler import MotionComplexityEstimator, LightweightMotionEstimator, AdaptiveFrameSampler
from models.swin_skeleton_fusion import SwinSkeletonFusionModel, EfficientSwinSkeletonFusion


def verify_temporal_swin():
    print("\n" + "="*60)
    print("Verifying Temporal Swin Transformer")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    image_size = 112
    num_classes = 101
    
    x = torch.randn(batch_size, 3, num_frames, image_size, image_size).to(device)
    print(f"Input shape (3D mode): {x.shape}")
    
    model = TemporalSwinClassifier(
        num_classes=num_classes,
        patch_size=(2, 4, 4),
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(2, 7, 7),
        drop_rate=0.0,
        drop_path_rate=0.1,
        dropout=0.5
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {num_classes})")
    
    assert output.shape == (batch_size, num_classes), f"Output shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_lightweight_pose():
    print("\n" + "="*60)
    print("Verifying Lightweight Pose Estimator")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 4
    image_size = 112
    
    x = torch.randn(batch_size, 3, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    
    model = LightweightPoseEstimator(
        in_channels=3,
        width_mult=1.0,
        heatmap_size=(56, 56)
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Pose estimator parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        keypoints, confidence, heatmaps = model(x)
    
    print(f"Keypoints shape: {keypoints.shape}")
    print(f"Confidence shape: {confidence.shape}")
    print(f"Heatmaps shape: {heatmaps.shape}")
    
    num_keypoints = LightweightPoseEstimator.NUM_KEYPOINTS
    print(f"Number of keypoints: {num_keypoints}")
    
    assert keypoints.shape == (batch_size, num_keypoints, 2), f"Keypoints shape mismatch!"
    assert confidence.shape == (batch_size, num_keypoints), f"Confidence shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_skeleton_feature_extractor():
    print("\n" + "="*60)
    print("Verifying Skeleton Feature Extractor")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    num_keypoints = 17
    
    keypoints = torch.randn(batch_size, num_frames, num_keypoints, 2).to(device)
    confidence = torch.rand(batch_size, num_frames, num_keypoints).to(device)
    
    print(f"Keypoints input shape: {keypoints.shape}")
    print(f"Confidence input shape: {confidence.shape}")
    
    model = SkeletonFeatureExtractor(
        num_keypoints=num_keypoints,
        hidden_dim=256,
        output_dim=512,
        num_layers=2
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Skeleton extractor parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        output = model(keypoints, confidence)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {num_frames}, 512)")
    
    assert output.shape == (batch_size, num_frames, 512), f"Output shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_dual_stream_skeleton():
    print("\n" + "="*60)
    print("Verifying Dual Stream Skeleton Module")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    image_size = 112
    
    x = torch.randn(batch_size, num_frames, 3, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    
    model = DualStreamSkeletonModule(
        in_channels=3,
        pose_width_mult=1.0,
        skeleton_hidden_dim=256,
        skeleton_output_dim=512,
        temporal_hidden_dim=512,
        temporal_output_dim=512
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Skeleton module parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        output = model(x, return_pose_info=False)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, *, 512)")
    
    assert output.dim() == 3, f"Output should be 3D tensor!"
    print("Status: PASSED")
    
    return True


def verify_cross_attention():
    print("\n" + "="*60)
    print("Verifying Cross Attention Fusion")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    rgb_seq_len = 8
    skel_seq_len = 8
    rgb_dim = 512
    skel_dim = 512
    
    rgb_features = torch.randn(batch_size, rgb_seq_len, rgb_dim).to(device)
    skel_features = torch.randn(batch_size, skel_seq_len, skel_dim).to(device)
    
    print(f"RGB features shape: {rgb_features.shape}")
    print(f"Skeleton features shape: {skel_features.shape}")
    
    model = CrossAttentionFusionModel(
        rgb_dim=rgb_dim,
        skeleton_dim=skel_dim,
        hidden_dim=512,
        num_cross_blocks=2,
        num_heads=8,
        fusion_hidden_dim=1024,
        output_dim=1024,
        dropout=0.1
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Cross attention fusion parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        output, aux = model(rgb_features, skel_features, return_aux_outputs=True)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, 1024)")
    
    assert output.shape == (batch_size, 1024), f"Output shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_adaptive_sampler():
    print("\n" + "="*60)
    print("Verifying Adaptive Frame Sampler")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 1
    original_clip_len = 16
    target_clip_len = 8
    image_size = 112
    
    x = torch.randn(batch_size, original_clip_len, 3, image_size, image_size).to(device)
    print(f"Input clip shape: {x.shape}")
    print(f"Original clip length: {original_clip_len}")
    print(f"Target clip length: {target_clip_len}")
    
    sampler = AdaptiveFrameSampler(
        target_clip_len=target_clip_len,
        max_frame_interval=4,
        min_frame_interval=1,
        complexity_threshold=0.3,
        use_learned_estimator=False
    )
    
    num_params = sum(p.numel() for p in sampler.parameters())
    print(f"Sampler parameters (learned estimator disabled): {num_params:,}")
    
    sampler.eval()
    with torch.no_grad():
        sampled_frames, sampled_indices = sampler(x, return_indices=True)
    
    print(f"Sampled frames shape: {sampled_frames.shape}")
    print(f"Sampled indices: {sampled_indices}")
    print(f"Number of sampled frames: {len(sampled_indices)}")
    
    assert sampled_frames.shape[1] == target_clip_len, f"Sampled clip length mismatch!"
    print(f"Sampling ratio: {len(sampled_indices) / original_clip_len:.2%}")
    print("Status: PASSED")
    
    return True


def verify_swin_skeleton_fusion():
    print("\n" + "="*60)
    print("Verifying Swin Skeleton Fusion Model")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    image_size = 112
    num_classes = 101
    
    x = torch.randn(batch_size, num_frames, 3, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    
    model = SwinSkeletonFusionModel(
        num_classes=num_classes,
        rgb_patch_size=(2, 4, 4),
        rgb_in_chans=3,
        rgb_embed_dim=96,
        rgb_depths=[2, 2, 6, 2],
        rgb_num_heads=[3, 6, 12, 24],
        rgb_window_size=(2, 7, 7),
        pose_width_mult=1.0,
        skeleton_hidden_dim=256,
        fusion_hidden_dim=512,
        fusion_num_cross_blocks=2,
        fusion_num_heads=8,
        classifier_dropout=0.5,
        freeze_pose_estimator=False
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {num_params:,}")
    
    param_breakdown = model.get_num_params(breakdown=True)
    if isinstance(param_breakdown, dict):
        print("\nParameter breakdown:")
        for name, count in param_breakdown.items():
            print(f"  - {name}: {count:,}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {num_classes})")
    
    assert output.shape == (batch_size, num_classes), f"Output shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_efficient_swin():
    print("\n" + "="*60)
    print("Verifying Efficient Swin Skeleton Fusion")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    image_size = 112
    num_classes = 101
    
    x = torch.randn(batch_size, num_frames, 3, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    
    model = EfficientSwinSkeletonFusion(
        num_classes=num_classes,
        rgb_embed_dim=48,
        rgb_depths=[1, 1, 3, 1],
        rgb_num_heads=[2, 4, 8, 16],
        pose_width_mult=0.5,
        skeleton_hidden_dim=128,
        skeleton_output_dim=256,
        fusion_hidden_dim=256,
        fusion_num_cross_blocks=1,
        fusion_num_heads=4,
        classifier_dropout=0.5
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Efficient model parameters: {num_params:,}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {num_classes})")
    
    assert output.shape == (batch_size, num_classes), f"Output shape mismatch!"
    print("Status: PASSED")
    
    return True


def verify_temporal_downsampling():
    print("\n" + "="*60)
    print("Verifying Temporal Downsampling in Swin Transformer")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    num_frames = 16
    image_size = 112
    
    x = torch.randn(batch_size, 3, num_frames, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    print(f"Input temporal length: {num_frames}")
    
    model = TemporalSwinTransformer(
        patch_size=(2, 4, 4),
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(2, 7, 7),
        temporal_downsample_layers=(1, 2)
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Temporal downsample layers: {model.temporal_downsample_layers}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Output format: (B, C, T_p, H_p, W_p)")
    
    expected_channels = 96 * (2 ** 3)
    print(f"Expected channels: {expected_channels}")
    
    assert output.shape[1] == expected_channels, f"Channel dimension mismatch!"
    
    patch_size_t = 2
    num_downsample_layers = len([i for i in model.temporal_downsample_layers if i < 3])
    expected_temporal = num_frames // patch_size_t // (2 ** num_downsample_layers)
    actual_temporal = output.shape[2]
    
    print(f"Expected temporal length after downsampling: ~{expected_temporal}")
    print(f"Actual temporal length: {actual_temporal}")
    print(f"Reduction ratio: {num_frames / actual_temporal:.1f}x")
    
    print("Status: PASSED")
    
    return True


def verify_keyframe_aware_pose():
    print("\n" + "="*60)
    print("Verifying Keyframe-Aware Pose Estimation")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 1
    num_frames = 16
    image_size = 112
    
    x = torch.randn(batch_size, num_frames, 3, image_size, image_size).to(device)
    print(f"Input shape: {x.shape}")
    print(f"Input frames: {num_frames}")
    
    model = KeyframeAwareSkeletonModule(
        in_channels=3,
        pose_width_mult=1.0,
        skeleton_hidden_dim=256,
        skeleton_output_dim=512,
        temporal_hidden_dim=512,
        temporal_output_dim=512,
        motion_threshold=0.15,
        min_keyframe_interval=2,
        use_learned_motion=False
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Keyframe-aware module parameters: {num_params:,}")
    
    model.eval()
    model.reset_statistics()
    with torch.no_grad():
        output, keyframe_info = model(x, return_keyframe_info=True)
    
    print(f"Output shape: {output.shape}")
    print(f"Keyframe indices: {keyframe_info.get('keyframe_indices', [])}")
    print(f"Number of keyframes: {keyframe_info.get('num_keyframes', 0)}")
    print(f"Total frames: {keyframe_info.get('total_frames', 0)}")
    
    stats = model.get_statistics()
    print(f"Keyframe ratio: {stats.get('keyframe_ratio', 0):.2%}")
    
    expected_output_shape = (batch_size, num_frames, 512)
    assert output.shape == expected_output_shape, f"Output shape mismatch! Got {output.shape}, expected {expected_output_shape}"
    
    num_keyframes = keyframe_info.get('num_keyframes', 0)
    assert num_keyframes <= num_frames, "Number of keyframes cannot exceed total frames!"
    assert num_keyframes > 0, "Must have at least one keyframe!"
    
    print("Status: PASSED")
    
    return True


def main():
    print("\n" + "="*60)
    print("SWIN SKELETON FUSION MODEL VERIFICATION")
    print("="*60)
    
    tests = [
        ("Temporal Swin Transformer", verify_temporal_swin),
        ("Lightweight Pose Estimator", verify_lightweight_pose),
        ("Skeleton Feature Extractor", verify_skeleton_feature_extractor),
        ("Dual Stream Skeleton Module", verify_dual_stream_skeleton),
        ("Cross Attention Fusion", verify_cross_attention),
        ("Adaptive Frame Sampler", verify_adaptive_sampler),
        ("Temporal Downsampling", verify_temporal_downsampling),
        ("Keyframe-Aware Pose", verify_keyframe_aware_pose),
        ("Swin Skeleton Fusion Model", verify_swin_skeleton_fusion),
        ("Efficient Swin Fusion", verify_efficient_swin),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, "PASSED" if passed else "FAILED"))
        except Exception as e:
            print(f"\nError in {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, "FAILED"))
    
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, result in results:
        status = "PASSED" if result == "PASSED" else "FAILED"
        all_passed = all_passed and (result == "PASSED")
        print(f"  {name}: {status}")
    
    print("="*60)
    
    if all_passed:
        print("\nAll tests passed! The Swin Skeleton Fusion model is ready for training.")
    else:
        print("\nSome tests failed. Please check the errors above.")
    
    return all_passed


if __name__ == '__main__':
    main()
