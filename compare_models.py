import os
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
import json
from datetime import datetime

from configs.config import Config
from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel


def parse_args():
    parser = argparse.ArgumentParser(description='Compare ConvLSTM and C3D models')
    parser.add_argument('--convlstm_checkpoint', type=str, default=None,
                        help='Path to ConvLSTM checkpoint')
    parser.add_argument('--c3d_checkpoint', type=str, default=None,
                        help='Path to C3D checkpoint')
    parser.add_argument('--clip_len', type=int, default=16,
                        help='Number of frames per clip')
    parser.add_argument('--image_size', type=int, default=112,
                        help='Input image size')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for inference measurement')
    parser.add_argument('--num_runs', type=int, default=100,
                        help='Number of inference runs for timing')
    parser.add_argument('--warmup_runs', type=int, default=10,
                        help='Number of warmup runs before timing')
    parser.add_argument('--output_dir', type=str, default='./comparison',
                        help='Directory to save comparison results')
    
    return parser.parse_args()


def count_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        'trainable': trainable_params,
        'total': total_params
    }


def measure_inference_time(model, input_shape, device, num_runs=100, warmup_runs=10):
    model.eval()
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    torch.cuda.reset_peak_memory_stats(device)
    
    start_event = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    end_event = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    
    batch_times = []
    
    for _ in range(num_runs):
        if device.type == 'cuda':
            start_event.record()
        else:
            start_time = time.time()
        
        with torch.no_grad():
            _ = model(dummy_input)
        
        if device.type == 'cuda':
            end_event.record()
            torch.cuda.synchronize()
            elapsed = start_event.elapsed_time(end_event) / 1000
        else:
            elapsed = time.time() - start_time
        
        batch_times.append(elapsed)
    
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == 'cuda' else 0
    
    batch_times = np.array(batch_times)
    
    return {
        'mean_batch_time': np.mean(batch_times),
        'std_batch_time': np.std(batch_times),
        'mean_sample_time': np.mean(batch_times) / input_shape[0],
        'throughput': input_shape[0] / np.mean(batch_times),
        'peak_memory_mb': peak_memory
    }


def measure_forward_backward(model, input_shape, device, num_runs=50):
    model.train()
    
    dummy_input = torch.randn(*input_shape).to(device)
    dummy_target = torch.randint(0, 101, (input_shape[0],)).to(device)
    
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for _ in range(10):
        optimizer.zero_grad()
        output = model(dummy_input)
        loss = criterion(output, dummy_target)
        loss.backward()
        optimizer.step()
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    forward_times = []
    backward_times = []
    
    for _ in range(num_runs):
        optimizer.zero_grad()
        
        torch.cuda.synchronize()
        start = time.time()
        output = model(dummy_input)
        torch.cuda.synchronize()
        forward_times.append(time.time() - start)
        
        loss = criterion(output, dummy_target)
        
        torch.cuda.synchronize()
        start = time.time()
        loss.backward()
        torch.cuda.synchronize()
        backward_times.append(time.time() - start)
        
        optimizer.step()
    
    forward_times = np.array(forward_times)
    backward_times = np.array(backward_times)
    
    return {
        'mean_forward_time': np.mean(forward_times),
        'std_forward_time': np.std(forward_times),
        'mean_backward_time': np.mean(backward_times),
        'std_backward_time': np.std(backward_times),
        'mean_total_time': np.mean(forward_times + backward_times)
    }


def count_flops(model, input_shape, device):
    try:
        from thop import profile
        dummy_input = torch.randn(*input_shape).to(device)
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        return flops, params
    except ImportError:
        return None, None


def generate_comparison_report(convlstm_stats, c3d_stats, output_path):
    report = []
    report.append("="*80)
    report.append("MODEL COMPARISON REPORT: ConvLSTM vs C3D")
    report.append("="*80)
    report.append(f"\nGenerated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "-"*80)
    report.append("1. MODEL SIZE COMPARISON")
    report.append("-"*80)
    report.append(f"\n{'Metric':<30} {'ConvLSTM':<20} {'C3D':<20} {'Difference'}")
    report.append("-"*80)
    
    convlstm_params = convlstm_stats['parameters']['total']
    c3d_params = c3d_stats['parameters']['total']
    param_diff = (c3d_params - convlstm_params) / convlstm_params * 100
    
    report.append(f"{'Total Parameters':<30} {convlstm_params:>15,} {'':<5} {c3d_params:>15,} {'':<5} {param_diff:+.2f}%")
    
    convlstm_trainable = convlstm_stats['parameters']['trainable']
    c3d_trainable = c3d_stats['parameters']['trainable']
    trainable_diff = (c3d_trainable - convlstm_trainable) / convlstm_trainable * 100
    
    report.append(f"{'Trainable Parameters':<30} {convlstm_trainable:>15,} {'':<5} {c3d_trainable:>15,} {'':<5} {trainable_diff:+.2f}%")
    
    if convlstm_stats['flops'] and c3d_stats['flops']:
        convlstm_flops = convlstm_stats['flops']
        c3d_flops = c3d_stats['flops']
        flops_diff = (c3d_flops - convlstm_flops) / convlstm_flops * 100
        
        report.append(f"{'FLOPs (GFLOPs)':<30} {convlstm_flops/1e9:>15.2f} {'':<5} {c3d_flops/1e9:>15.2f} {'':<5} {flops_diff:+.2f}%")
    
    report.append("\n" + "-"*80)
    report.append("2. INFERENCE PERFORMANCE COMPARISON")
    report.append("-"*80)
    
    convlstm_inf = convlstm_stats['inference']
    c3d_inf = c3d_stats['inference']
    
    report.append(f"\n{'Metric':<30} {'ConvLSTM':<20} {'C3D':<20} {'ConvLSTM Speedup'}")
    report.append("-"*80)
    
    convlstm_batch_time = convlstm_inf['mean_batch_time'] * 1000
    c3d_batch_time = c3d_inf['mean_batch_time'] * 1000
    batch_speedup = c3d_inf['mean_batch_time'] / convlstm_inf['mean_batch_time']
    
    report.append(f"{'Batch Time (ms)':<30} {convlstm_batch_time:>15.2f} ± {convlstm_inf['std_batch_time']*1000:.2f}  {c3d_batch_time:>15.2f} ± {c3d_inf['std_batch_time']*1000:.2f}  {batch_speedup:.2f}x")
    
    convlstm_sample_time = convlstm_inf['mean_sample_time'] * 1000
    c3d_sample_time = c3d_inf['mean_sample_time'] * 1000
    sample_speedup = c3d_inf['mean_sample_time'] / convlstm_inf['mean_sample_time']
    
    report.append(f"{'Sample Time (ms)':<30} {convlstm_sample_time:>15.2f} {'':<5} {c3d_sample_time:>15.2f} {'':<5} {sample_speedup:.2f}x")
    
    convlstm_throughput = convlstm_inf['throughput']
    c3d_throughput = c3d_inf['throughput']
    throughput_ratio = convlstm_throughput / c3d_throughput
    
    report.append(f"{'Throughput (samples/s)':<30} {convlstm_throughput:>15.2f} {'':<5} {c3d_throughput:>15.2f} {'':<5} {throughput_ratio:.2f}x")
    
    if convlstm_inf['peak_memory_mb'] > 0 or c3d_inf['peak_memory_mb'] > 0:
        convlstm_mem = convlstm_inf['peak_memory_mb']
        c3d_mem = c3d_inf['peak_memory_mb']
        mem_diff = (c3d_mem - convlstm_mem) / convlstm_mem * 100 if convlstm_mem > 0 else 0
        
        report.append(f"{'Peak Memory (MB)':<30} {convlstm_mem:>15.2f} {'':<5} {c3d_mem:>15.2f} {'':<5} {mem_diff:+.2f}%")
    
    report.append("\n" + "-"*80)
    report.append("3. TRAINING PERFORMANCE COMPARISON")
    report.append("-"*80)
    
    convlstm_train = convlstm_stats['training']
    c3d_train = c3d_stats['training']
    
    report.append(f"\n{'Metric':<30} {'ConvLSTM':<20} {'C3D':<20} {'ConvLSTM Speedup'}")
    report.append("-"*80)
    
    convlstm_fwd = convlstm_train['mean_forward_time'] * 1000
    c3d_fwd = c3d_train['mean_forward_time'] * 1000
    fwd_speedup = c3d_train['mean_forward_time'] / convlstm_train['mean_forward_time']
    
    report.append(f"{'Forward Time (ms)':<30} {convlstm_fwd:>15.2f} ± {convlstm_train['std_forward_time']*1000:.2f}  {c3d_fwd:>15.2f} ± {c3d_train['std_forward_time']*1000:.2f}  {fwd_speedup:.2f}x")
    
    convlstm_bwd = convlstm_train['mean_backward_time'] * 1000
    c3d_bwd = c3d_train['mean_backward_time'] * 1000
    bwd_speedup = c3d_train['mean_backward_time'] / convlstm_train['mean_backward_time']
    
    report.append(f"{'Backward Time (ms)':<30} {convlstm_bwd:>15.2f} ± {convlstm_train['std_backward_time']*1000:.2f}  {c3d_bwd:>15.2f} ± {c3d_train['std_backward_time']*1000:.2f}  {bwd_speedup:.2f}x")
    
    convlstm_total = convlstm_train['mean_total_time'] * 1000
    c3d_total = c3d_train['mean_total_time'] * 1000
    total_speedup = c3d_train['mean_total_time'] / convlstm_train['mean_total_time']
    
    report.append(f"{'Total (Fwd+Bwd) (ms)':<30} {convlstm_total:>15.2f} {'':<5} {c3d_total:>15.2f} {'':<5} {total_speedup:.2f}x")
    
    report.append("\n" + "-"*80)
    report.append("4. SUMMARY")
    report.append("-"*80)
    report.append("""
ConvLSTM Advantages:
- Smaller model size (fewer parameters)
- Faster inference speed
- Lower memory footprint
- Better handling of temporal dependencies through gating mechanisms

C3D Advantages:
- Simpler architecture
- Direct 3D convolution for spatio-temporal features
- Potentially better parallelization on GPU

Key Differences:
- ConvLSTM uses recurrent connections with convolutional gates
- C3D uses 3D convolutions that operate directly on video cubes
- ConvLSTM may be better for longer sequences due to memory efficiency
- C3D may capture more local spatio-temporal patterns
""")
    
    report_text = "\n".join(report)
    
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    return report_text


def main():
    args = parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    config = Config()
    
    print('\n' + '='*60)
    print('Setting up ConvLSTM model...')
    print('='*60)
    
    convlstm_model = ConvLSTMModel(
        input_dim=3,
        hidden_dim=config.hidden_dim,
        kernel_size=tuple(config.kernel_size),
        num_layers=config.num_layers,
        num_classes=config.num_classes,
        dropout=0.0
    )
    convlstm_input_shape = (args.batch_size, args.clip_len, 3, args.image_size, args.image_size)
    
    if args.convlstm_checkpoint and os.path.isfile(args.convlstm_checkpoint):
        print(f'Loading ConvLSTM checkpoint from: {args.convlstm_checkpoint}')
        checkpoint = torch.load(args.convlstm_checkpoint, map_location=device)
        if 'model_state_dict' in checkpoint:
            convlstm_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            convlstm_model.load_state_dict(checkpoint)
    
    convlstm_model = convlstm_model.to(device)
    
    print('\n' + '='*60)
    print('Setting up C3D model...')
    print('='*60)
    
    c3d_model = C3DModel(
        num_classes=config.num_classes,
        dropout=0.0
    )
    c3d_input_shape = (args.batch_size, 3, args.clip_len, args.image_size, args.image_size)
    
    if args.c3d_checkpoint and os.path.isfile(args.c3d_checkpoint):
        print(f'Loading C3D checkpoint from: {args.c3d_checkpoint}')
        checkpoint = torch.load(args.c3d_checkpoint, map_location=device)
        if 'model_state_dict' in checkpoint:
            c3d_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            c3d_model.load_state_dict(checkpoint)
    
    c3d_model = c3d_model.to(device)
    
    print('\n' + '='*60)
    print('Measuring model parameters and FLOPs...')
    print('='*60)
    
    convlstm_params = count_parameters(convlstm_model)
    c3d_params = count_parameters(c3d_model)
    
    print(f'\nConvLSTM Parameters:')
    print(f'  Total: {convlstm_params["total"]:,}')
    print(f'  Trainable: {convlstm_params["trainable"]:,}')
    
    print(f'\nC3D Parameters:')
    print(f'  Total: {c3d_params["total"]:,}')
    print(f'  Trainable: {c3d_params["trainable"]:,}')
    
    convlstm_flops, _ = count_flops(convlstm_model, convlstm_input_shape, device)
    c3d_flops, _ = count_flops(c3d_model, c3d_input_shape, device)
    
    if convlstm_flops:
        print(f'\nConvLSTM FLOPs: {convlstm_flops/1e9:.2f} GFLOPs')
    if c3d_flops:
        print(f'C3D FLOPs: {c3d_flops/1e9:.2f} GFLOPs')
    
    print('\n' + '='*60)
    print('Measuring inference performance...')
    print('='*60)
    
    convlstm_inference = measure_inference_time(
        convlstm_model, convlstm_input_shape, device,
        num_runs=args.num_runs, warmup_runs=args.warmup_runs
    )
    print(f'\nConvLSTM Inference:')
    print(f'  Mean batch time: {convlstm_inference["mean_batch_time"]*1000:.2f} ms')
    print(f'  Mean sample time: {convlstm_inference["mean_sample_time"]*1000:.2f} ms')
    print(f'  Throughput: {convlstm_inference["throughput"]:.2f} samples/s')
    if convlstm_inference['peak_memory_mb'] > 0:
        print(f'  Peak memory: {convlstm_inference["peak_memory_mb"]:.2f} MB')
    
    c3d_inference = measure_inference_time(
        c3d_model, c3d_input_shape, device,
        num_runs=args.num_runs, warmup_runs=args.warmup_runs
    )
    print(f'\nC3D Inference:')
    print(f'  Mean batch time: {c3d_inference["mean_batch_time"]*1000:.2f} ms')
    print(f'  Mean sample time: {c3d_inference["mean_sample_time"]*1000:.2f} ms')
    print(f'  Throughput: {c3d_inference["throughput"]:.2f} samples/s')
    if c3d_inference['peak_memory_mb'] > 0:
        print(f'  Peak memory: {c3d_inference["peak_memory_mb"]:.2f} MB')
    
    print('\n' + '='*60)
    print('Measuring training performance...')
    print('='*60)
    
    convlstm_training = measure_forward_backward(
        convlstm_model, convlstm_input_shape, device, num_runs=50
    )
    print(f'\nConvLSTM Training:')
    print(f'  Mean forward: {convlstm_training["mean_forward_time"]*1000:.2f} ms')
    print(f'  Mean backward: {convlstm_training["mean_backward_time"]*1000:.2f} ms')
    print(f'  Mean total: {convlstm_training["mean_total_time"]*1000:.2f} ms')
    
    c3d_training = measure_forward_backward(
        c3d_model, c3d_input_shape, device, num_runs=50
    )
    print(f'\nC3D Training:')
    print(f'  Mean forward: {c3d_training["mean_forward_time"]*1000:.2f} ms')
    print(f'  Mean backward: {c3d_training["mean_backward_time"]*1000:.2f} ms')
    print(f'  Mean total: {c3d_training["mean_total_time"]*1000:.2f} ms')
    
    convlstm_stats = {
        'parameters': convlstm_params,
        'flops': convlstm_flops,
        'inference': convlstm_inference,
        'training': convlstm_training
    }
    
    c3d_stats = {
        'parameters': c3d_params,
        'flops': c3d_flops,
        'inference': c3d_inference,
        'training': c3d_training
    }
    
    print('\n' + '='*60)
    print('Generating comparison report...')
    print('='*60)
    
    report_path = os.path.join(args.output_dir, 'model_comparison_report.txt')
    report_text = generate_comparison_report(convlstm_stats, c3d_stats, report_path)
    print(report_text)
    
    json_path = os.path.join(args.output_dir, 'model_comparison_stats.json')
    stats_to_save = {
        'convlstm': {
            'parameters': int(convlstm_params['total']),
            'trainable_parameters': int(convlstm_params['trainable']),
            'flops_gflops': float(convlstm_flops/1e9) if convlstm_flops else None,
            'inference': {
                'batch_time_ms': float(convlstm_inference['mean_batch_time'] * 1000),
                'sample_time_ms': float(convlstm_inference['mean_sample_time'] * 1000),
                'throughput_samples_per_sec': float(convlstm_inference['throughput']),
                'peak_memory_mb': float(convlstm_inference['peak_memory_mb'])
            },
            'training': {
                'forward_time_ms': float(convlstm_training['mean_forward_time'] * 1000),
                'backward_time_ms': float(convlstm_training['mean_backward_time'] * 1000),
                'total_time_ms': float(convlstm_training['mean_total_time'] * 1000)
            }
        },
        'c3d': {
            'parameters': int(c3d_params['total']),
            'trainable_parameters': int(c3d_params['trainable']),
            'flops_gflops': float(c3d_flops/1e9) if c3d_flops else None,
            'inference': {
                'batch_time_ms': float(c3d_inference['mean_batch_time'] * 1000),
                'sample_time_ms': float(c3d_inference['mean_sample_time'] * 1000),
                'throughput_samples_per_sec': float(c3d_inference['throughput']),
                'peak_memory_mb': float(c3d_inference['peak_memory_mb'])
            },
            'training': {
                'forward_time_ms': float(c3d_training['mean_forward_time'] * 1000),
                'backward_time_ms': float(c3d_training['mean_backward_time'] * 1000),
                'total_time_ms': float(c3d_training['mean_total_time'] * 1000)
            }
        },
        'comparison': {
            'parameter_ratio': float(c3d_params['total'] / convlstm_params['total']),
            'inference_speedup': float(c3d_inference['mean_sample_time'] / convlstm_inference['mean_sample_time']),
            'throughput_ratio': float(convlstm_inference['throughput'] / c3d_inference['throughput']),
            'training_speedup': float(c3d_training['mean_total_time'] / convlstm_training['mean_total_time'])
        }
    }
    
    with open(json_path, 'w') as f:
        json.dump(stats_to_save, f, indent=2)
    
    print(f'\nComparison report saved to: {report_path}')
    print(f'Statistics saved to: {json_path}')


if __name__ == '__main__':
    main()