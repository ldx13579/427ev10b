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
from data.ucf101_dataset import UCF101DataModule
from utils.utils import AverageMeter, accuracy, save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Train ConvLSTM or C3D for UCF101')
    parser.add_argument('--model', type=str, default='convlstm', choices=['convlstm', 'c3d'],
                        help='Model to train: convlstm or c3d')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing UCF101 video files')
    parser.add_argument('--annotation_dir', type=str, required=True,
                        help='Directory containing UCF101 annotation files')
    parser.add_argument('--split_id', type=int, default=1,
                        help='UCF101 split ID (1, 2, or 3)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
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
    
    for i, (inputs, targets) in pbar:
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


def validate(model, val_loader, criterion, device, epoch, config, writer):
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
        
        for i, (inputs, targets) in pbar:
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
    overall_accuracy = np.mean(all_preds == all_targets) * 100
    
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


def main():
    args = parse_args()
    config = Config()
    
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
    
    mode = '3d' if args.model == 'c3d' else 'conv'
    data_module = UCF101DataModule(
        root_dir=config.data_dir,
        annotation_path=config.annotation_dir,
        split_id=config.split_id,
        clip_len=config.clip_len,
        frame_interval=config.frame_interval,
        image_size=(config.image_size, config.image_size),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        mode=mode
    )
    data_module.setup()
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    
    print(f'Train samples: {len(data_module.train_dataset)}')
    print(f'Val samples: {len(data_module.val_dataset)}')
    
    if args.model == 'convlstm':
        model = ConvLSTMModel(
            input_dim=3,
            hidden_dim=config.hidden_dim,
            kernel_size=tuple(config.kernel_size),
            num_layers=config.num_layers,
            num_classes=config.num_classes,
            dropout=config.dropout
        )
    else:
        model = C3DModel(
            num_classes=config.num_classes,
            dropout=config.dropout
        )
    
    model = model.to(device)
    print(f'Model parameters: {sum(p.numel() for p in model.parameters())}')
    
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
    
    if args.resume:
        if os.path.isfile(args.resume):
            print(f'Loading checkpoint: {args.resume}')
            checkpoint = load_checkpoint(args.resume, model, optimizer)
            start_epoch = checkpoint['epoch']
            best_top1 = checkpoint.get('best_top1', 0.0)
            print(f'Resumed from epoch {start_epoch}')
        else:
            print(f'No checkpoint found at {args.resume}')
    
    writer = SummaryWriter(os.path.join(args.log_dir, args.model))
    
    print(f'\nStarting training for {config.epochs} epochs...')
    print(f'Model: {args.model}')
    print(f'Learning rate: {config.lr}')
    print(f'Batch size: {config.batch_size}')
    print('=' * 50)
    
    for epoch in range(start_epoch, config.epochs):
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
                }, is_best, args.save_dir, prefix=args.model)
    
    writer.close()
    print(f'\nTraining complete! Best Top-1 accuracy: {best_top1:.2f}%')


if __name__ == '__main__':
    main()