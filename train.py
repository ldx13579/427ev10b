import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from configs.config import Config
from models.convlstm import ConvLSTMModel
from models.c3d import C3DModel
from models.differential_attention import DifferentialAttentionModel
from data.ucf101_dataset import UCF101DataModule
from data.hmdb51_dataset import HMDB51DataModule
from utils.utils import AverageMeter, accuracy, save_checkpoint, load_checkpoint, set_seed


DATASET_INFO = {
    'ucf101': {'num_classes': 101, 'name': 'UCF-101'},
    'hmdb51': {'num_classes': 51, 'name': 'HMDB-51'}
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train video action recognition models')
    parser.add_argument('--model', type=str, default='diff_attn', 
                        choices=['convlstm', 'c3d', 'diff_attn'],
                        help='Model to train: convlstm, c3d, or diff_attn')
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
    
    print(f'\nTrain Epoch: {epoch + 1} | '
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
    
    print(f'\nValidation Epoch: {epoch + 1} | '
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
            kernel_size=tuple(config.kernel_size),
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
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return model


def get_data_module(args):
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
            seed=args.seed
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
            seed=args.seed
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    
    return data_module


def main():
    args = parse_args()
    config = Config()
    
    if args.seed is not None:
        set_seed(args.seed)
        print(f'Random seed set to: {args.seed}')
    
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
    print(f'Using device: {device}')
    
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    print(f'\n' + '='*60)
    print(f'Training Configuration')
    print('='*60)
    print(f'  Dataset: {dataset_info["name"]} ({num_classes} classes)')
    print(f'  Model: {args.model}')
    if args.model == 'diff_attn':
        print(f'  - Base Channels: {args.base_channels}')
        print(f'  - Attention Heads: {args.num_heads}')
        print(f'  - Diff Blocks: {args.num_diff_blocks}')
        print(f'  - CTR Module: {"Disabled" if args.no_ctr else "Enabled"}')
        if not args.no_ctr:
            print(f'  - CTR Groups: {args.ctr_num_groups}')
    print(f'  Epochs: {config.epochs}')
    print(f'  Batch Size: {config.batch_size}')
    print(f'  Learning Rate: {config.lr}')
    print(f'  Clip Length: {args.clip_len}')
    print(f'  Image Size: {args.image_size}')
    print('='*60)
    
    data_module = get_data_module(args)
    data_module.setup()
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    print(f'\nData Loaders:')
    print(f'  Train batches: {len(train_loader)} (drop_last=True)')
    print(f'  Val batches: {len(val_loader)} (drop_last=True)')
    print(f'  Test batches: {len(test_loader)} (drop_last=False)')
    
    model = get_model(args, num_classes)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nModel Parameters:')
    print(f'  Total: {num_params:,}')
    print(f'  Trainable: {num_trainable_params:,}')
    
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
            print(f'\nLoading checkpoint: {args.resume}')
            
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
                print('Learning rate scheduler state restored successfully')
                print(f'Current learning rate: {get_current_lr(optimizer):.6f}')
            
            print(f'Resumed from epoch {start_epoch}')
        else:
            print(f'No checkpoint found at {args.resume}')
    
    experiment_name = f'{args.dataset}_{args.model}'
    writer = SummaryWriter(os.path.join(args.log_dir, experiment_name))
    
    print(f'\n' + '='*60)
    print(f'Starting training for {config.epochs} epochs...')
    print(f'  Scheduler milestones: {config.lr_steps}')
    print(f'  Scheduler gamma: {config.lr_gamma}')
    if scheduler_resumed:
        print(f'  Scheduler state: RESUMED from checkpoint')
    print('='*60)
    
    for epoch in range(start_epoch, config.epochs):
        current_lr = get_current_lr(optimizer)
        print(f'\nEpoch {epoch + 1}/{config.epochs} - Learning Rate: {current_lr:.6f}')
        writer.add_scalar('train/learning_rate', current_lr, epoch)
        
        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, config, writer
        )
        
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
                    }
                }, is_best, args.save_dir, prefix=experiment_name)
    
    writer.close()
    print(f'\n' + '='*60)
    print(f'Training complete!')
    print(f'  Best Top-1 accuracy (Val): {best_top1:.2f}%')
    print(f'  Final epoch: {config.epochs}')
    print('='*60)
    
    print(f'\nRunning final evaluation on test set...')
    test_loss, test_top1, test_top5, test_overall = validate(
        model, test_loader, criterion, device, config.epochs - 1, config, writer=None
    )
    
    print(f'\n' + '='*60)
    print('FINAL TEST SET PERFORMANCE')
    print('='*60)
    print(f'  Dataset: {dataset_info["name"]}')
    print(f'  Model: {args.model}')
    print(f'  Test Loss: {test_loss:.4f}')
    print(f'  Test Top-1 Accuracy: {test_top1:.2f}%')
    print(f'  Test Top-5 Accuracy: {test_top5:.2f}%')
    print(f'  Test Overall Accuracy: {test_overall:.2f}%')
    print('='*60)
    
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
    
    results_path = os.path.join(args.save_dir, f'{experiment_name}_results.json')
    import json
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved to: {results_path}')


if __name__ == '__main__':
    main()