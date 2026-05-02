import os
import shutil
import torch
import numpy as np
import logging
import json
import hashlib
from datetime import datetime


def setup_logger(name, log_file=None, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


data_logger = setup_logger('data_loader')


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


def generate_cache_key(*args, **kwargs):
    key_parts = list(args) + [str(kwargs)]
    key_string = '_'.join(str(p) for p in key_parts)
    return hashlib.md5(key_string.encode()).hexdigest()[:16]


def load_video_cache(cache_dir, cache_key):
    if not os.path.exists(cache_dir):
        return None
    
    cache_file = os.path.join(cache_dir, f'{cache_key}.json')
    if not os.path.exists(cache_file):
        return None
    
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        
        data_logger.info(f"Loaded video cache from {cache_file}")
        return cache_data
    except Exception as e:
        data_logger.warning(f"Failed to load cache from {cache_file}: {e}")
        return None


def save_video_cache(cache_dir, cache_key, cache_data):
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
    
    cache_file = os.path.join(cache_dir, f'{cache_key}.json')
    
    try:
        cache_data['_timestamp'] = datetime.now().isoformat()
        
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
        
        data_logger.info(f"Saved video cache to {cache_file}")
        return True
    except Exception as e:
        data_logger.warning(f"Failed to save cache to {cache_file}: {e}")
        return False


def clear_video_cache(cache_dir, cache_key=None):
    if cache_key:
        cache_file = os.path.join(cache_dir, f'{cache_key}.json')
        if os.path.exists(cache_file):
            os.remove(cache_file)
            data_logger.info(f"Cleared cache: {cache_file}")
    else:
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            data_logger.info(f"Cleared all cache in: {cache_dir}")