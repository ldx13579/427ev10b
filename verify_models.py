import torch
import torch.nn as nn
from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel
from models.differential_attention import DifferentialAttentionModel

print("=" * 60)
print("Verifying all video action recognition models")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

batch_size = 2
clip_len = 16
image_size = 112
num_classes_ucf101 = 101
num_classes_hmdb51 = 51

models_to_test = [
    ('ConvLSTM', 'conv', num_classes_ucf101),
    ('C3D', '3d', num_classes_ucf101),
    ('DifferentialAttention (with CTR)', 'conv', num_classes_ucf101),
    ('DifferentialAttention (no CTR)', 'conv', num_classes_ucf101),
]

print(f"\nInput configuration:")
print(f"  Batch size: {batch_size}")
print(f"  Clip length: {clip_len}")
print(f"  Image size: {image_size}x{image_size}")
print(f"  UCF101 classes: {num_classes_ucf101}")
print(f"  HMDB51 classes: {num_classes_hmdb51}")

for name, mode, num_classes in models_to_test:
    print(f"\n{'=' * 60}")
    print(f"Testing: {name}")
    print("=" * 60)
    
    try:
        if name == 'ConvLSTM':
            model = ConvLSTMModel(
                input_dim=3,
                hidden_dim=[64, 128, 256],
                kernel_size=[(3, 3), (3, 3), (3, 3)],
                num_layers=3,
                num_classes=num_classes,
                dropout=0.5
            )
            input_shape = (batch_size, clip_len, 3, image_size, image_size)
        elif name == 'C3D':
            model = C3DModel(
                num_classes=num_classes,
                dropout=0.5
            )
            input_shape = (batch_size, 3, clip_len, image_size, image_size)
        elif 'with CTR' in name:
            model = DifferentialAttentionModel(
                in_channels=3,
                base_channels=64,
                num_classes=num_classes,
                num_heads=8,
                num_diff_blocks=3,
                dropout=0.5,
                use_ctr=True,
                ctr_num_groups=4
            )
            input_shape = (batch_size, clip_len, 3, image_size, image_size)
        else:
            model = DifferentialAttentionModel(
                in_channels=3,
                base_channels=64,
                num_classes=num_classes,
                num_heads=8,
                num_diff_blocks=3,
                dropout=0.5,
                use_ctr=False,
                ctr_num_groups=4
            )
            input_shape = (batch_size, clip_len, 3, image_size, image_size)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Input shape: {input_shape}")
        
        model = model.to(device)
        model.eval()
        
        dummy_input = torch.randn(*input_shape).to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"  Output shape: {output.shape}")
        print(f"  Expected output shape: ({batch_size}, {num_classes})")
        
        assert output.shape == (batch_size, num_classes), f"Output shape mismatch!"
        
        print(f"  Status: PASSED")
        
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            
    except Exception as e:
        print(f"  Status: FAILED")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'=' * 60}")
print("Model verification complete!")
print("=" * 60)
