import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from configs.config import Config
from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel
from data.ucf101_dataset import UCF101Dataset
from utils.utils import AverageMeter, accuracy


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate ConvLSTM or C3D on UCF101')
    parser.add_argument('--model', type=str, default='convlstm', choices=['convlstm', 'c3d'],
                        help='Model to evaluate: convlstm or c3d')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing UCF101 video files')
    parser.add_argument('--annotation_dir', type=str, required=True,
                        help='Directory containing UCF101 annotation files')
    parser.add_argument('--split_id', type=int, default=1,
                        help='UCF101 split ID (1, 2, or 3)')
    parser.add_argument('--clip_len', type=int, default=16,
                        help='Number of frames per clip')
    parser.add_argument('--frame_interval', type=int, default=1,
                        help='Interval between sampled frames')
    parser.add_argument('--image_size', type=int, default=112,
                        help='Input image size')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--num_clips', type=int, default=10,
                        help='Number of clips to sample per video for evaluation')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save evaluation results')
    parser.add_argument('--save_confusion_matrix', action='store_true',
                        help='Save confusion matrix plot')
    
    return parser.parse_args()


def evaluate_model(model, dataloader, criterion, device, num_clips=1):
    model.eval()
    
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    all_preds = []
    all_targets = []
    all_video_preds = {}
    all_video_targets = {}
    
    end = time.time()
    
    with torch.no_grad():
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Evaluating')
        
        for i, (inputs, targets) in pbar:
            batch_size = inputs.size(0)
            
            if num_clips > 1:
                all_clip_outputs = []
                for clip_idx in range(num_clips):
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    all_clip_outputs.append(outputs.unsqueeze(1))
                
                outputs = torch.mean(torch.cat(all_clip_outputs, dim=1), dim=1)
            else:
                inputs = inputs.to(device)
                outputs = model(inputs)
            
            targets = targets.to(device)
            loss = criterion(outputs, targets)
            
            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), batch_size)
            top1.update(prec1[0], batch_size)
            top5.update(prec5[0], batch_size)
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            if i % 10 == 0:
                pbar.set_postfix({
                    'Top1': f'{top1.avg:.2f}%',
                    'Top5': f'{top5.avg:.2f}%'
                })
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    overall_accuracy = np.mean(all_preds == all_targets) * 100
    
    results = {
        'loss': losses.avg,
        'top1': top1.avg,
        'top5': top5.avg,
        'overall_accuracy': overall_accuracy,
        'predictions': all_preds,
        'targets': all_targets,
        'inference_time': batch_time.avg
    }
    
    return results


def measure_inference_time(model, input_shape, device, num_runs=100, warmup_runs=10):
    model.eval()
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    start_time = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    total_time = time.time() - start_time
    avg_time_per_batch = total_time / num_runs
    avg_time_per_sample = avg_time_per_batch / input_shape[0]
    
    return {
        'total_time': total_time,
        'avg_time_per_batch': avg_time_per_batch,
        'avg_time_per_sample': avg_time_per_sample,
        'samples_per_second': input_shape[0] / avg_time_per_batch
    }


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_flops(model, input_shape, device):
    try:
        from thop import profile
        dummy_input = torch.randn(*input_shape).to(device)
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        return flops, params
    except ImportError:
        return None, None


def generate_classification_report(targets, predictions, class_names=None):
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(len(np.unique(targets)))]
    
    report = classification_report(
        targets, predictions,
        target_names=class_names,
        output_dict=True
    )
    return report


def plot_confusion_matrix(targets, predictions, class_names=None, save_path=None):
    cm = confusion_matrix(targets, predictions)
    
    plt.figure(figsize=(20, 16))
    if class_names is None:
        class_names = [str(i) for i in range(len(np.unique(targets)))]
    
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Confusion matrix saved to: {save_path}')
    else:
        plt.show()
    
    return cm


def main():
    args = parse_args()
    config = Config()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    mode = '3d' if args.model == 'c3d' else 'conv'
    
    test_dataset = UCF101Dataset(
        root_dir=args.data_dir,
        annotation_path=args.annotation_dir,
        split='test',
        split_id=args.split_id,
        clip_len=args.clip_len,
        frame_interval=args.frame_interval,
        image_size=(args.image_size, args.image_size),
        mode=mode
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f'Test samples: {len(test_dataset)}')
    
    if args.model == 'convlstm':
        model = ConvLSTMModel(
            input_dim=3,
            hidden_dim=config.hidden_dim,
            kernel_size=tuple(config.kernel_size),
            num_layers=config.num_layers,
            num_classes=config.num_classes,
            dropout=0.0
        )
        input_shape = (1, args.clip_len, 3, args.image_size, args.image_size)
    else:
        model = C3DModel(
            num_classes=config.num_classes,
            dropout=0.0
        )
        input_shape = (1, 3, args.clip_len, args.image_size, args.image_size)
    
    if os.path.isfile(args.checkpoint):
        print(f'Loading checkpoint from: {args.checkpoint}')
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print('Checkpoint loaded successfully!')
    else:
        raise FileNotFoundError(f'No checkpoint found at: {args.checkpoint}')
    
    model = model.to(device)
    model.eval()
    
    num_params = count_parameters(model)
    print(f'\nModel Parameters: {num_params:,}')
    
    flops, _ = count_flops(model, input_shape, device)
    if flops:
        print(f'Model FLOPs: {flops/1e9:.2f} GFLOPs')
    
    print('\nMeasuring inference time...')
    inference_stats = measure_inference_time(model, input_shape, device, num_runs=100)
    print(f'Average time per sample: {inference_stats["avg_time_per_sample"]*1000:.2f} ms')
    print(f'Samples per second: {inference_stats["samples_per_second"]:.2f}')
    
    criterion = nn.CrossEntropyLoss()
    
    print('\nRunning evaluation on test set...')
    results = evaluate_model(
        model, test_loader, criterion, device,
        num_clips=args.num_clips
    )
    
    print('\n' + '='*50)
    print('EVALUATION RESULTS')
    print('='*50)
    print(f'Test Loss: {results["loss"]:.4f}')
    print(f'Top-1 Accuracy: {results["top1"]:.2f}%')
    print(f'Top-5 Accuracy: {results["top5"]:.2f}%')
    print(f'Overall Accuracy: {results["overall_accuracy"]:.2f}%')
    
    class_names = None
    if hasattr(test_dataset, 'class_to_idx'):
        idx_to_class = {v: k for k, v in test_dataset.class_to_idx.items()}
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    
    report = generate_classification_report(
        results['targets'], results['predictions'], class_names
    )
    
    report_path = os.path.join(args.output_dir, f'{args.model}_classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f'Classification Report for {args.model}\n')
        f.write('='*60 + '\n\n')
        f.write(f'Top-1 Accuracy: {results["top1"]:.2f}%\n')
        f.write(f'Top-5 Accuracy: {results["top5"]:.2f}%\n')
        f.write(f'Overall Accuracy: {results["overall_accuracy"]:.2f}%\n\n')
        f.write('Per-class metrics:\n')
        f.write('-'*60 + '\n')
        for class_name, metrics in report.items():
            if isinstance(metrics, dict):
                f.write(f'\n{class_name}:\n')
                f.write(f'  Precision: {metrics["precision"]:.4f}\n')
                f.write(f'  Recall: {metrics["recall"]:.4f}\n')
                f.write(f'  F1-Score: {metrics["f1-score"]:.4f}\n')
                f.write(f'  Support: {metrics["support"]}\n')
    
    print(f'\nClassification report saved to: {report_path}')
    
    if args.save_confusion_matrix:
        cm_path = os.path.join(args.output_dir, f'{args.model}_confusion_matrix.png')
        _ = plot_confusion_matrix(
            results['targets'], results['predictions'],
            class_names=class_names,
            save_path=cm_path
        )
    
    results_file = os.path.join(args.output_dir, f'{args.model}_results.npz')
    np.savez(
        results_file,
        predictions=results['predictions'],
        targets=results['targets'],
        top1=results['top1'],
        top5=results['top5'],
        loss=results['loss'],
        num_params=num_params,
        inference_time_ms=inference_stats['avg_time_per_sample']*1000,
        samples_per_second=inference_stats['samples_per_second']
    )
    print(f'Results saved to: {results_file}')
    
    print('\n' + '='*50)
    print('SUMMARY')
    print('='*50)
    print(f'Model: {args.model}')
    print(f'Parameters: {num_params:,}')
    print(f'Inference Time: {inference_stats["avg_time_per_sample"]*1000:.2f} ms/sample')
    print(f'Throughput: {inference_stats["samples_per_second"]:.2f} samples/s')
    print(f'Top-1 Accuracy: {results["top1"]:.2f}%')
    print(f'Top-5 Accuracy: {results["top5"]:.2f}%')


if __name__ == '__main__':
    main()