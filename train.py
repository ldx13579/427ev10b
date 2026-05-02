import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import json

from configs.config import Config
from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel
from models.differential_attention import DifferentialAttentionModel
from models.temporal_swin import TemporalSwinClassifier
from models.swin_skeleton_fusion import SwinSkeletonFusionModel, EfficientSwinSkeletonFusion
from models.adaptive_sampler import AdaptiveFrameSampler, AdaptiveSamplingDataLoaderWrapper
from data.ucf101_dataset import UCF101DataModule
from data.hmdb51_dataset import HMDB51DataModule
from utils.utils import AverageMeter, accuracy, save_checkpoint, load_checkpoint, set_seed, data_logger


DATASET_INFO = {
    'ucf101': {'num_classes': 101, 'name': 'UCF-101'},
    'hmdb51': {'num_classes': 51, 'name': 'HMDB-51'}
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train video action recognition models')
    parser.add_argument('--model', type=str, default='swin_skeleton', 
                        choices=['convlstm', 'c3d', 'diff_attn', 'temporal_swin', 'swin_skeleton', 'efficient_swin'],
                        help='Model to train: convlstm, c3d, diff_attn, temporal_swin, swin_skeleton, or efficient_swin')
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'hmdb51'],
                        help='Dataset to use: ucf101 or hmdb51')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing video files')
    parser.add_argument('--annotation_dir', type=str, required=True,
                        help='Directory containing annotation files')
    parser.add_argument('--split_id', type=int, default=1,
                        help='Split ID (1, 2, or 3 for UCF101; 1, 2, 3 for HMDB51)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Fraction of training data to use for validation')
    parser.add_argument('--clip_len', type=int, default=16,
                        help='Number of frames per clip')
    parser.add_argument('--frame_interval', type=int, default=1,
                        help='Interval between sampled frames')
    parser.add_argument('--image_size', type=int, default=112,
                        help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory for tensorboard logs')
    parser.add_argument('--cache_dir', type=str, default='./data_cache',
                        help='Directory for video cache files')
    parser.add_argument('--print_freq', type=int, default=10,
                        help='Print frequency')
    parser.add_argument('--eval_freq', type=int, default=1,
                        help='Evaluation frequency (in epochs)')
    parser.add_argument('--save_freq', type=int, default=5,
                        help='Checkpoint save frequency (in epochs)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    parser.add_argument('--no_ctr', action='store_true',
                        help='Disable Channel Temporal Reorganization module')
    parser.add_argument('--ctr_num_groups', type=int, default=4,
                        help='Number of groups for CTR module')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--num_diff_blocks', type=int, default=3,
                        help='Number of differential attention blocks')
    parser.add_argument('--base_channels', type=int, default=64,
                        help='Base channels for the model')
    
    parser.add_argument('--swin_embed_dim', type=int, default=96,
                        help='Embedding dimension for Swin Transformer')
    parser.add_argument('--swin_depths', type=int, nargs='+', default=[2, 2, 6, 2],
                        help='Depths for each Swin stage')
    parser.add_argument('--swin_num_heads', type=int, nargs='+', default=[3, 6, 12, 24],
                        help='Number of heads for each Swin stage')
    parser.add_argument('--swin_window_size', type=int, nargs='+', default=[2, 7, 7],
                        help='Window size for Swin Transformer (T, H, W)')
    
    parser.add_argument('--skeleton_hidden_dim', type=int, default=256,
                        help='Hidden dimension for skeleton feature extractor')
    parser.add_argument('--fusion_hidden_dim', type=int, default=512,
                        help='Hidden dimension for cross-attention fusion')
    parser.add_argument('--fusion_num_blocks', type=int, default=2,
                        help='Number of cross-attention fusion blocks')
    parser.add_argument('--freeze_pose_estimator', action='store_true',
                        help='Freeze the pose estimator during training')
    parser.add_argument('--pose_width_mult', type=float, default=1.0,
                        help='Width multiplier for lightweight pose estimator')
    
    parser.add_argument('--use_adaptive_sampling', action='store_true',
                        help='Enable adaptive frame sampling')
    parser.add_argument('--adaptive_target_clip_len', type=int, default=8,
                        help='Target clip length for adaptive sampling')
    parser.add_argument('--adaptive_max_interval', type=int, default=4,
                        help='Maximum frame interval for adaptive sampling')
    parser.add_argument('--adaptive_threshold', type=float, default=0.3,
                        help='Complexity threshold for adaptive sampling')
    parser.add_argument('--use_learned_motion', action='store_true',
                        help='Use learned motion estimator for adaptive sampling')
    
    return parser.parse_args()


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, config, writer):
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    end = time.time()
    
    pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                desc=f'Epoch {epoch + 1} [Train]')
    
    for i, batch in pbar:
        if batch is None:
            continue
        
        inputs, targets = batch
        if inputs is None or targets is None:
            continue
        
        data_time.update(time.time() - end)
        
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1[0], inputs.size(0))
        top5.update(prec5[0], inputs.size(0))
        
        optimizer.zero_grad()
        loss.backward()
        
        if config.clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_gradient)
        
        optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if i % config.print_freq == 0:
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Top1': f'{top1.avg:.2f}%',
                'Top5': f'{top5.avg:.2f}%',
                'Time': f'{batch_time.avg:.3f}s'
            })
            
            global_step = epoch * len(train_loader) + i
            writer.add_scalar('train/loss', losses.avg, global_step)
            writer.add_scalar('train/top1', top1.avg, global_step)
            writer.add_scalar('train/top5', top5.avg, global_step)
    
    data_logger.info(f'\nTrain Epoch: {epoch + 1} | '
          f'Loss: {losses.avg:.4f} | '
          f'Top1: {top1.avg:.2f}% | '
          f'Top5: {top5.avg:.2f}% | '
          f'Time: {batch_time.sum:.2f}s')
    
    return losses.avg, top1.avg, top5.avg


def validate(model, val_loader, criterion, device, epoch, config, writer=None):
    model.eval()
    
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    end = time.time()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(enumerate(val_loader), total=len(val_loader),
                    desc=f'Epoch {epoch + 1} [Val]')
        
        for i, batch in pbar:
            if batch is None:
                continue
            
            inputs, targets = batch
            if inputs is None or targets is None:
                continue
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1[0], inputs.size(0))
            top5.update(prec5[0], inputs.size(0))
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            if i % config.print_freq == 0:
                pbar.set_postfix({
                    'Loss': f'{losses.avg:.4f}',
                    'Top1': f'{top1.avg:.2f}%',
                    'Top5': f'{top5.avg:.2f}%'
                })
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    overall_accuracy = np.mean(all_preds == all_targets) * 100 if len(all_preds) > 0 else 0.0
    
    data_logger.info(f'\nValidation Epoch: {epoch + 1} | '
          f'Loss: {losses.avg:.4f} | '
          f'Top1: {top1.avg:.2f}% | '
          f'Top5: {top5.avg:.2f}% | '
          f'Overall Acc: {overall_accuracy:.2f}% | '
          f'Time: {batch_time.sum:.2f}s')
    
    if writer is not None:
        global_step = (epoch + 1) * len(val_loader)
        writer.add_scalar('val/loss', losses.avg, global_step)
        writer.add_scalar('val/top1', top1.avg, global_step)
        writer.add_scalar('val/top5', top5.avg, global_step)
    
    return losses.avg, top1.avg, top5.avg, overall_accuracy


def get_current_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def get_model(args, num_classes):
    if args.model == 'convlstm':
        from configs.config import Config
        config = Config()
        model = ConvLSTMModel(
            input_dim=3,
            hidden_dim=config.hidden_dim,
            kernel_size=config.kernel_size,
            num_layers=config.num_layers,
            num_classes=num_classes,
            dropout=config.dropout
        )
    elif args.model == 'c3d':
        model = C3DModel(
            num_classes=num_classes,
            dropout=0.5
        )
    elif args.model == 'diff_attn':
        model = DifferentialAttentionModel(
            in_channels=3,
            base_channels=args.base_channels,
            num_classes=num_classes,
            num_heads=args.num_heads,
            num_diff_blocks=args.num_diff_blocks,
            dropout=0.5,
            use_ctr=not args.no_ctr,
            ctr_num_groups=args.ctr_num_groups
        )
    elif args.model == 'temporal_swin':
        model = TemporalSwinClassifier(
            num_classes=num_classes,
            patch_size=(2, 4, 4),
            in_chans=3,
            embed_dim=args.swin_embed_dim,
            depths=args.swin_depths,
            num_heads=args.swin_num_heads,
            window_size=tuple(args.swin_window_size),
            drop_rate=0.0,
            drop_path_rate=0.1,
            classifier_dropout=0.5
        )
    elif args.model == 'swin_skeleton':
        model = SwinSkeletonFusionModel(
            num_classes=num_classes,
            rgb_patch_size=(2, 4, 4),
            rgb_in_chans=3,
            rgb_embed_dim=args.swin_embed_dim,
            rgb_depths=args.swin_depths,
            rgb_num_heads=args.swin_num_heads,
            rgb_window_size=tuple(args.swin_window_size),
            rgb_drop_rate=0.0,
            rgb_drop_path_rate=0.1,
            pose_width_mult=args.pose_width_mult,
            skeleton_hidden_dim=args.skeleton_hidden_dim,
            skeleton_output_dim=args.skeleton_hidden_dim * 2,
            temporal_hidden_dim=args.fusion_hidden_dim,
            fusion_hidden_dim=args.fusion_hidden_dim,
            fusion_num_cross_blocks=args.fusion_num_blocks,
            fusion_num_heads=args.num_heads,
            fusion_mlp_ratio=4.0,
            fusion_output_dim=args.fusion_hidden_dim * 2,
            fusion_dropout=0.1,
            classifier_dropout=0.5,
            freeze_pose_estimator=args.freeze_pose_estimator
        )
    elif args.model == 'efficient_swin':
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
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return model


def get_data_module(args):
    use_cache = args.cache_dir is not None and os.path.exists(args.cache_dir) or args.cache_dir
    
    if args.dataset == 'ucf101':
        mode = '3d' if args.model == 'c3d' else 'conv'
        data_module = UCF101DataModule(
            root_dir=args.data_dir,
            annotation_path=args.annotation_dir,
            split_id=args.split_id,
            clip_len=args.clip_len,
            frame_interval=args.frame_interval,
            image_size=(args.image_size, args.image_size),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            mode=mode,
            val_split=args.val_split,
            val_drop_last=True,
            seed=args.seed,
            cache_dir=args.cache_dir,
            use_cache=use_cache
        )
    elif args.dataset == 'hmdb51':
        mode = '3d' if args.model == 'c3d' else 'conv'
        data_module = HMDB51DataModule(
            root_dir=args.data_dir,
            annotation_path=args.annotation_dir,
            split_id=args.split_id,
            clip_len=args.clip_len,
            frame_interval=args.frame_interval,
            image_size=(args.image_size, args.image_size),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            mode=mode,
            val_split=args.val_split,
            val_drop_last=True,
            seed=args.seed,
            cache_dir=args.cache_dir,
            use_cache=use_cache
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    
    return data_module


def main():
    args = parse_args()
    config = Config()
    
    if args.seed is not None:
        set_seed(args.seed)
        data_logger.info(f'Random seed set to: {args.seed}')
    
    dataset_info = DATASET_INFO[args.dataset]
    num_classes = dataset_info['num_classes']
    
    config.model = args.model
    config.data_dir = args.data_dir
    config.annotation_dir = args.annotation_dir
    config.split_id = args.split_id
    config.clip_len = args.clip_len
    config.frame_interval = args.frame_interval
    config.image_size = args.image_size
    config.num_workers = args.num_workers
    config.print_freq = args.print_freq
    config.eval_freq = args.eval_freq
    config.save_freq = args.save_freq
    config.val_split = args.val_split
    config.num_classes = num_classes
    
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_logger.info(f'Using device: {device}')
    
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
    
    data_logger.info(f'\n' + '='*60)
    data_logger.info(f'Training Configuration')
    data_logger.info('='*60)
    data_logger.info(f'  Dataset: {dataset_info["name"]} ({num_classes} classes)')
    data_logger.info(f'  Model: {args.model}')
    
    if args.model == 'diff_attn':
        data_logger.info(f'  - Base Channels: {args.base_channels}')
        data_logger.info(f'  - Attention Heads: {args.num_heads}')
        data_logger.info(f'  - Diff Blocks: {args.num_diff_blocks}')
        data_logger.info(f'  - CTR Module: {"Disabled" if args.no_ctr else "Enabled"}')
        if not args.no_ctr:
            data_logger.info(f'  - CTR Groups: {args.ctr_num_groups}')
    elif args.model in ['temporal_swin', 'swin_skeleton']:
        data_logger.info(f'  - Swin Embed Dim: {args.swin_embed_dim}')
        data_logger.info(f'  - Swin Depths: {args.swin_depths}')
        data_logger.info(f'  - Swin Heads: {args.swin_num_heads}')
        data_logger.info(f'  - Window Size: {args.swin_window_size}')
        if args.model == 'swin_skeleton':
            data_logger.info(f'  - Skeleton Hidden Dim: {args.skeleton_hidden_dim}')
            data_logger.info(f'  - Fusion Hidden Dim: {args.fusion_hidden_dim}')
            data_logger.info(f'  - Fusion Blocks: {args.fusion_num_blocks}')
            data_logger.info(f'  - Freeze Pose Estimator: {args.freeze_pose_estimator}')
    elif args.model == 'efficient_swin':
        data_logger.info(f'  - Efficient lightweight configuration')
    
    if args.use_adaptive_sampling:
        data_logger.info(f'\n  Adaptive Sampling: Enabled')
        data_logger.info(f'  - Target Clip Length: {args.adaptive_target_clip_len}')
        data_logger.info(f'  - Max Frame Interval: {args.adaptive_max_interval}')
        data_logger.info(f'  - Complexity Threshold: {args.adaptive_threshold}')
        data_logger.info(f'  - Learned Motion Estimator: {args.use_learned_motion}')
    
    data_logger.info(f'\n  Epochs: {config.epochs}')
    data_logger.info(f'  Batch Size: {config.batch_size}')
    data_logger.info(f'  Learning Rate: {config.lr}')
    data_logger.info(f'  Clip Length: {args.clip_len}')
    data_logger.info(f'  Image Size: {args.image_size}')
    data_logger.info('='*60)
    
    data_module = get_data_module(args)
    data_module.setup()
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    adaptive_sampler = None
    if args.use_adaptive_sampling:
        data_logger.info('\nInitializing adaptive frame sampler...')
        adaptive_sampler = AdaptiveFrameSampler(
            target_clip_len=args.adaptive_target_clip_len,
            max_frame_interval=args.adaptive_max_interval,
            min_frame_interval=1,
            complexity_threshold=args.adaptive_threshold,
            use_learned_estimator=args.use_learned_motion
        )
        
        train_loader = AdaptiveSamplingDataLoaderWrapper(
            base_loader=train_loader,
            sampler=adaptive_sampler,
            target_clip_len=args.adaptive_target_clip_len,
            device=device if args.use_learned_motion else None
        )
        
        val_loader = AdaptiveSamplingDataLoaderWrapper(
            base_loader=val_loader,
            sampler=adaptive_sampler,
            target_clip_len=args.adaptive_target_clip_len,
            device=device if args.use_learned_motion else None
        )
    
    data_logger.info(f'\nData Loaders:')
    data_logger.info(f'  Train batches: {len(train_loader)} (drop_last=True)')
    data_logger.info(f'  Val batches: {len(val_loader)} (drop_last=True)')
    data_logger.info(f'  Test batches: {len(test_loader)} (drop_last=False)')
    
    model = get_model(args, num_classes)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    data_logger.info(f'\nModel Parameters:')
    data_logger.info(f'  Total: {num_params:,}')
    data_logger.info(f'  Trainable: {num_trainable_params:,}')
    
    if hasattr(model, 'get_num_params') and callable(getattr(model, 'get_num_params')):
        try:
            param_breakdown = model.get_num_params(breakdown=True)
            if isinstance(param_breakdown, dict):
                data_logger.info(f'\n  Parameter Breakdown:')
                for name, count in param_breakdown.items():
                    data_logger.info(f'    - {name}: {count:,}')
        except:
            pass
    
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        nesterov=config.nesterov
    )
    
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config.lr_steps,
        gamma=config.lr_gamma
    )
    
    start_epoch = 0
    best_top1 = 0.0
    scheduler_resumed = False
    
    if args.resume:
        if os.path.isfile(args.resume):
            data_logger.info(f'\nLoading checkpoint: {args.resume}')
            
            checkpoint = load_checkpoint(
                args.resume, 
                model, 
                optimizer, 
                scheduler,
                map_location=device
            )
            
            start_epoch = checkpoint['epoch']
            best_top1 = checkpoint.get('best_top1', 0.0)
            
            if 'scheduler_state_dict' in checkpoint:
                scheduler_resumed = True
                data_logger.info('Learning rate scheduler state restored successfully')
                data_logger.info(f'Current learning rate: {get_current_lr(optimizer):.6f}')
            
            data_logger.info(f'Resumed from epoch {start_epoch}')
        else:
            data_logger.info(f'No checkpoint found at {args.resume}')
    
    experiment_name = f'{args.dataset}_{args.model}'
    writer = SummaryWriter(os.path.join(args.log_dir, experiment_name))
    
    data_logger.info(f'\n' + '='*60)
    data_logger.info(f'Starting training for {config.epochs} epochs...')
    data_logger.info(f'  Scheduler milestones: {config.lr_steps}')
    data_logger.info(f'  Scheduler gamma: {config.lr_gamma}')
    if scheduler_resumed:
        data_logger.info(f'  Scheduler state: RESUMED from checkpoint')
    data_logger.info('='*60)
    
    for epoch in range(start_epoch, config.epochs):
        current_lr = get_current_lr(optimizer)
        data_logger.info(f'\nEpoch {epoch + 1}/{config.epochs} - Learning Rate: {current_lr:.6f}')
        writer.add_scalar('train/learning_rate', current_lr, epoch)
        
        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, config, writer
        )
        
        if args.use_adaptive_sampling and adaptive_sampler is not None:
            stats = adaptive_sampler.get_statistics()
            data_logger.info(f'\nAdaptive Sampling Statistics:')
            data_logger.info(f'  Total frames processed: {stats.get("total_frames_processed", 0)}')
            data_logger.info(f'  Total frames sampled: {stats.get("total_frames_sampled", 0)}')
            if stats.get('total_frames_processed', 0) > 0:
                sampling_ratio = stats.get('total_frames_sampled', 0) / stats.get('total_frames_processed', 1)
                data_logger.info(f'  Sampling ratio: {sampling_ratio:.2%}')
                writer.add_scalar('train/sampling_ratio', sampling_ratio, epoch)
        
        scheduler.step()
        
        if (epoch + 1) % config.eval_freq == 0:
            val_loss, val_top1, val_top5, val_overall = validate(
                model, val_loader, criterion, device, epoch, config, writer
            )
            
            is_best = val_top1 > best_top1
            best_top1 = max(val_top1, best_top1)
            
            if is_best or (epoch + 1) % config.save_freq == 0:
                save_checkpoint({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_top1': best_top1,
                    'train_loss': train_loss,
                    'train_top1': train_top1,
                    'val_loss': val_loss,
                    'val_top1': val_top1,
                    'dataset': args.dataset,
                    'model_type': args.model,
                    'config': {
                        'lr': config.lr,
                        'lr_steps': config.lr_steps,
                        'lr_gamma': config.lr_gamma,
                        'batch_size': config.batch_size,
                        'epochs': config.epochs,
                        'clip_len': args.clip_len,
                        'image_size': args.image_size,
                        'use_adaptive_sampling': args.use_adaptive_sampling,
                        'adaptive_target_clip_len': args.adaptive_target_clip_len if args.use_adaptive_sampling else None,
                    }
                }, is_best, args.save_dir, prefix=experiment_name)
    
    writer.close()
    data_logger.info(f'\n' + '='*60)
    data_logger.info(f'Training complete!')
    data_logger.info(f'  Best Top-1 accuracy (Val): {best_top1:.2f}%')
    data_logger.info(f'  Final epoch: {config.epochs}')
    data_logger.info('='*60)
    
    data_logger.info(f'\nRunning final evaluation on test set...')
    test_loss, test_top1, test_top5, test_overall = validate(
        model, test_loader, criterion, device, config.epochs - 1, config, writer=None
    )
    
    data_logger.info(f'\n' + '='*60)
    data_logger.info('FINAL TEST SET PERFORMANCE')
    data_logger.info('='*60)
    data_logger.info(f'  Dataset: {dataset_info["name"]}')
    data_logger.info(f'  Model: {args.model}')
    data_logger.info(f'  Test Loss: {test_loss:.4f}')
    data_logger.info(f'  Test Top-1 Accuracy: {test_top1:.2f}%')
    data_logger.info(f'  Test Top-5 Accuracy: {test_top5:.2f}%')
    data_logger.info(f'  Test Overall Accuracy: {test_overall:.2f}%')
    
    if args.use_adaptive_sampling and adaptive_sampler is not None:
        stats = adaptive_sampler.get_statistics()
        data_logger.info(f'\n  Adaptive Sampling Statistics:')
        data_logger.info(f'    - Total frames processed: {stats.get("total_frames_processed", 0)}')
        data_logger.info(f'    - Total frames sampled: {stats.get("total_frames_sampled", 0)}')
        if stats.get('total_frames_processed', 0) > 0:
            sampling_ratio = stats.get('total_frames_sampled', 0) / stats.get('total_frames_processed', 1)
            data_logger.info(f'    - Sampling ratio: {sampling_ratio:.2%}')
            data_logger.info(f'    - Expected computation reduction: {(1 - sampling_ratio):.2%}')
    
    data_logger.info('='*60)
    
    results = {
        'dataset': args.dataset,
        'model': args.model,
        'test_loss': test_loss,
        'test_top1': test_top1,
        'test_top5': test_top5,
        'best_val_top1': best_top1,
        'num_parameters': num_params,
        'num_trainable_parameters': num_trainable_params,
    }
    
    if args.use_adaptive_sampling and adaptive_sampler is not None:
        stats = adaptive_sampler.get_statistics()
        results['adaptive_sampling'] = {
            'target_clip_len': args.adaptive_target_clip_len,
            'max_interval': args.adaptive_max_interval,
            'threshold': args.adaptive_threshold,
            'total_frames_processed': stats.get('total_frames_processed', 0),
            'total_frames_sampled': stats.get('total_frames_sampled', 0),
            'sampling_ratio': stats.get('sampling_ratio', 0) if 'sampling_ratio' in stats else 
                (stats.get('total_frames_sampled', 0) / stats.get('total_frames_processed', 1) 
                 if stats.get('total_frames_processed', 0) > 0 else 0)
        }
    
    results_path = os.path.join(args.save_dir, f'{experiment_name}_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    data_logger.info(f'\nResults saved to: {results_path}')


if __name__ == '__main__':
    main()
