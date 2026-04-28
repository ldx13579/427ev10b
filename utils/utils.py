import os
import shutil
import torch
import numpy as np


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_checkpoint(state, is_best, save_dir, prefix='model'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    epoch = state.get('epoch', 0)
    filename = os.path.join(save_dir, f'{prefix}_checkpoint_epoch_{epoch}.pth.tar')
    torch.save(state, filename)
    print(f'Checkpoint saved: {filename}')
    
    latest_filename = os.path.join(save_dir, f'{prefix}_checkpoint_latest.pth.tar')
    shutil.copyfile(filename, latest_filename)
    
    if is_best:
        best_filename = os.path.join(save_dir, f'{prefix}_model_best.pth.tar')
        shutil.copyfile(filename, best_filename)
        print(f'New best model saved: {best_filename}')


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, map_location=None):
    if map_location is None:
        map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    
    print(f'Loading checkpoint from: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print('Model state loaded successfully')
    else:
        model.load_state_dict(checkpoint)
        print('Model state loaded (legacy format)')
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print('Optimizer state loaded successfully')
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print('Scheduler state loaded successfully - learning rate schedule restored')
    
    return checkpoint


def get_class_weights(dataset, num_classes):
    labels = [label for _, label in dataset.video_list]
    label_counts = np.bincount(labels, minlength=num_classes)
    total_samples = len(labels)
    
    class_weights = total_samples / (num_classes * label_counts + 1e-6)
    class_weights = torch.FloatTensor(class_weights)
    
    return class_weights


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience=10, mode='max', verbose=False):
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if self.mode not in ['min', 'max']:
            raise ValueError("mode must be 'min' or 'max'")
        
        if self.mode == 'min':
            self.is_better = lambda score, best: score < best
        else:
            self.is_better = lambda score, best: score > best

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f'EarlyStopping: best score updated to {score:.4f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping: counter {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop