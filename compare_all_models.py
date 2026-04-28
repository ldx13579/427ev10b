import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Any, Tuple

from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel
from models.differential_attention import DifferentialAttentionModel
from configs.config import Config


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def count_flops(model: nn.Module, input_shape: Tuple, device: torch.device) -> float:
    try:
        from thop import profile
        dummy_input = torch.randn(*input_shape).to(device)
        flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
        return flops
    except ImportError:
        return None
    except Exception as e:
        print(f"Warning: FLOPs calculation failed: {e}")
        return None


def measure_inference_time(
    model: nn.Module,
    input_shape: Tuple,
    device: torch.device,
    num_runs: int = 100,
    warmup_runs: int = 10
) -> Dict[str, float]:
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
        'mean_batch_time_ms': float(np.mean(batch_times) * 1000),
        'std_batch_time_ms': float(np.std(batch_times) * 1000),
        'mean_sample_time_ms': float(np.mean(batch_times) / input_shape[0] * 1000),
        'samples_per_second': float(input_shape[0] / np.mean(batch_times)),
        'peak_memory_mb': float(peak_memory)
    }


def get_model(
    model_name: str,
    num_classes: int,
    config: Config,
    base_channels: int = 64,
    num_heads: int = 8,
    num_diff_blocks: int = 3,
    use_ctr: bool = True,
    ctr_num_groups: int = 4
) -> nn.Module:
    if model_name == 'convlstm':
        model = ConvLSTMModel(
            input_dim=3,
            hidden_dim=config.hidden_dim,
            kernel_size=tuple(config.kernel_size),
            num_layers=config.num_layers,
            num_classes=num_classes,
            dropout=config.dropout
        )
    elif model_name == 'c3d':
        model = C3DModel(
            num_classes=num_classes,
            dropout=0.5
        )
    elif model_name == 'diff_attn':
        model = DifferentialAttentionModel(
            in_channels=3,
            base_channels=base_channels,
            num_classes=num_classes,
            num_heads=num_heads,
            num_diff_blocks=num_diff_blocks,
            dropout=0.5,
            use_ctr=use_ctr,
            ctr_num_groups=ctr_num_groups
        )
    elif model_name == 'diff_attn_no_ctr':
        model = DifferentialAttentionModel(
            in_channels=3,
            base_channels=base_channels,
            num_classes=num_classes,
            num_heads=num_heads,
            num_diff_blocks=num_diff_blocks,
            dropout=0.5,
            use_ctr=False,
            ctr_num_groups=ctr_num_groups
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def get_input_shape(
    model_name: str,
    batch_size: int,
    clip_len: int,
    image_size: int
) -> Tuple:
    if model_name == 'c3d':
        return (batch_size, 3, clip_len, image_size, image_size)
    else:
        return (batch_size, clip_len, 3, image_size, image_size)


def generate_comparison_report(
    results: Dict[str, Dict],
    datasets: List[str],
    models: List[str],
    output_path: str
) -> str:
    lines = []
    lines.append("="*100)
    lines.append("VIDEO ACTION RECOGNITION MODEL COMPARISON REPORT")
    lines.append("="*100)
    lines.append(f"\nGenerated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Datasets: {', '.join(datasets)}")
    lines.append(f"Models: {', '.join(models)}")
    
    for dataset in datasets:
        lines.append(f"\n{'='*100}")
        lines.append(f"DATASET: {dataset.upper()}")
        lines.append("="*100)
        
        dataset_results = {k: v for k, v in results.items() if dataset in k}
        
        lines.append(f"\n{'Model':<25} {'Total Params':<15} {'Trainable Params':<15} {'FLOPs (G)':<12}")
        lines.append("-"*70)
        
        for model_name in models:
            key = f"{dataset}_{model_name}"
            if key in dataset_results:
                r = dataset_results[key]
                params = r.get('total_params', 'N/A')
                trainable = r.get('trainable_params', 'N/A')
                flops = r.get('flops_gflops', 'N/A')
                
                params_str = f"{params:,}" if params != 'N/A' else 'N/A'
                trainable_str = f"{trainable:,}" if trainable != 'N/A' else 'N/A'
                flops_str = f"{flops:.2f}" if flops != 'N/A' else 'N/A'
                
                lines.append(f"{model_name:<25} {params_str:<15} {trainable_str:<15} {flops_str:<12}")
        
        lines.append(f"\n{'Model':<25} {'Batch Time (ms)':<15} {'Sample Time (ms)':<15} {'Throughput (samp/s)':<18} {'Memory (MB)':<12}")
        lines.append("-"*85)
        
        for model_name in models:
            key = f"{dataset}_{model_name}"
            if key in dataset_results:
                r = dataset_results[key]
                inference = r.get('inference', {})
                
                batch_time = inference.get('mean_batch_time_ms', 'N/A')
                sample_time = inference.get('mean_sample_time_ms', 'N/A')
                throughput = inference.get('samples_per_second', 'N/A')
                memory = inference.get('peak_memory_mb', 'N/A')
                
                batch_time_str = f"{batch_time:.2f}" if batch_time != 'N/A' else 'N/A'
                sample_time_str = f"{sample_time:.2f}" if sample_time != 'N/A' else 'N/A'
                throughput_str = f"{throughput:.2f}" if throughput != 'N/A' else 'N/A'
                memory_str = f"{memory:.1f}" if memory != 'N/A' else 'N/A'
                
                lines.append(f"{model_name:<25} {batch_time_str:<15} {sample_time_str:<15} {throughput_str:<18} {memory_str:<12}")
        
        if 'ucf101_diff_attn' in results and 'ucf101_convlstm' in results:
            lines.append(f"\n{'='*100}")
            lines.append(f"RELATIVE PERFORMANCE (vs ConvLSTM as baseline)")
            lines.append("="*100)
            
            baseline_key = f"{dataset}_convlstm"
            if baseline_key in results:
                baseline = results[baseline_key]
                baseline_inf = baseline.get('inference', {})
                
                lines.append(f"\n{'Model':<25} {'Param Efficiency':<18} {'Speedup':<15} {'Memory Efficiency':<18}")
                lines.append("-"*76)
                lines.append(f"{'convlstm (baseline)':<25} {'1.00x':<18} {'1.00x':<15} {'1.00x':<18}")
                
                for model_name in models:
                    if model_name == 'convlstm':
                        continue
                    
                    key = f"{dataset}_{model_name}"
                    if key in results:
                        r = results[key]
                        r_inf = r.get('inference', {})
                        
                        param_eff = baseline.get('total_params', 1) / r.get('total_params', 1) if r.get('total_params', 1) > 0 else 1
                        
                        baseline_time = baseline_inf.get('mean_sample_time_ms', 1)
                        r_time = r_inf.get('mean_sample_time_ms', 1)
                        speedup = baseline_time / r_time if r_time > 0 else 1
                        
                        baseline_mem = baseline_inf.get('peak_memory_mb', 1)
                        r_mem = r_inf.get('peak_memory_mb', 1)
                        mem_eff = baseline_mem / r_mem if r_mem > 0 else 1
                        
                        lines.append(f"{model_name:<25} {param_eff:.2f}x{'':<10} {speedup:.2f}x{'':<10} {mem_eff:.2f}x{'':<10}")
    
    lines.append(f"\n{'='*100}")
    lines.append("KEY OBSERVATIONS")
    lines.append("="*100)
    lines.append("""
1. Differential Attention (diff_attn) Advantages:
   - Automatic motion residual learning between consecutive frames
   - Background suppression through differential attention mechanism
   - Channel Temporal Reorganization (CTR) for multi-scale temporal modeling
   - Better handling of fine-grained motion patterns

2. ConvLSTM Advantages:
   - Proven recurrent architecture for video understanding
   - Explicit memory gates for long-term temporal dependencies
   - Mature and well-studied approach

3. C3D Advantages:
   - Simple 3D convolution architecture
   - Direct spatio-temporal feature learning
   - Good parallelization on GPU

4. Key Design Differences:
   - diff_attn: Uses attention mechanism with explicit frame differencing
   - convlstm: Uses recurrent connections with convolutional gates
   - c3d: Uses 3D convolutions over spatial-temporal volumes
""")
    
    report_text = "\n".join(lines)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    return report_text


def main():
    parser = argparse.ArgumentParser(description='Compare all video action recognition models')
    parser.add_argument('--datasets', type=str, nargs='+', default=['ucf101', 'hmdb51'],
                        help='Datasets to compare: ucf101, hmdb51')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['convlstm', 'c3d', 'diff_attn', 'diff_attn_no_ctr'],
                        help='Models to compare: convlstm, c3d, diff_attn, diff_attn_no_ctr')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for inference measurement')
    parser.add_argument('--clip_len', type=int, default=16,
                        help='Number of frames per clip')
    parser.add_argument('--image_size', type=int, default=112,
                        help='Input image size')
    parser.add_argument('--num_runs', type=int, default=100,
                        help='Number of inference runs for timing')
    parser.add_argument('--output_dir', type=str, default='./comparison_results',
                        help='Directory to save comparison results')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device('cpu')
        print("Using CPU for comparison")
    else:
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    config = Config()
    
    dataset_info = {
        'ucf101': 101,
        'hmdb51': 51
    }
    
    results = {}
    
    print("\n" + "="*60)
    print("Starting Model Comparison")
    print("="*60)
    
    for dataset in args.datasets:
        num_classes = dataset_info[dataset]
        
        for model_name in args.models:
            print(f"\n{'='*60}")
            print(f"Evaluating: {dataset.upper()} - {model_name}")
            print("="*60)
            
            try:
                if model_name == 'diff_attn_no_ctr':
                    model = get_model(
                        'diff_attn', num_classes, config,
                        use_ctr=False
                    )
                else:
                    model = get_model(model_name, num_classes, config)
                
                model = model.to(device)
                model.eval()
                
                total_params, trainable_params = count_parameters(model)
                print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")
                
                input_shape = get_input_shape(model_name, args.batch_size, args.clip_len, args.image_size)
                print(f"Input shape: {input_shape}")
                
                flops = count_flops(model, input_shape, device)
                if flops:
                    print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
                else:
                    print("FLOPs: N/A (install thop for accurate calculation)")
                
                print("\nMeasuring inference performance...")
                inference_stats = measure_inference_time(
                    model, input_shape, device,
                    num_runs=args.num_runs
                )
                print(f"  Mean batch time: {inference_stats['mean_batch_time_ms']:.2f} ms")
                print(f"  Mean sample time: {inference_stats['mean_sample_time_ms']:.2f} ms")
                print(f"  Throughput: {inference_stats['samples_per_second']:.2f} samples/sec")
                if inference_stats['peak_memory_mb'] > 0:
                    print(f"  Peak memory: {inference_stats['peak_memory_mb']:.1f} MB")
                
                key = f"{dataset}_{model_name}"
                results[key] = {
                    'dataset': dataset,
                    'model': model_name,
                    'total_params': total_params,
                    'trainable_params': trainable_params,
                    'flops_gflops': flops / 1e9 if flops else None,
                    'inference': inference_stats,
                    'input_shape': input_shape,
                    'num_classes': num_classes
                }
                
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"Error evaluating {model_name} on {dataset}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    json_path = os.path.join(args.output_dir, 'comparison_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {json_path}")
    
    report_path = os.path.join(args.output_dir, 'comparison_report.txt')
    report_text = generate_comparison_report(
        results, args.datasets, args.models, report_path
    )
    print(f"\nReport saved to: {report_path}")
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE")
    print("="*60)
    print(f"\nResults directory: {args.output_dir}")
    print("\nSummary of evaluated configurations:")
    for key in results.keys():
        print(f"  - {key}")


if __name__ == '__main__':
    main()