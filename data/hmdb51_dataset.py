import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, SubsetRandomSampler
from torchvision import transforms
from typing import List, Tuple, Optional, Dict
import random
from collections import defaultdict

from data.ucf101_dataset import (
    VideoDecodeError, 
    robust_collate_fn,
    RobustBatchSampler
)
from utils.utils import (
    data_logger, 
    generate_cache_key, 
    load_video_cache, 
    save_video_cache
)


class HMDB51Dataset(Dataset):
    CLASS_NAMES = [
        'brush_hair', 'cartwheel', 'catch', 'chew', 'clap', 'climb',
        'climb_stairs', 'dive', 'draw_sword', 'dribble', 'drink', 'eat',
        'fall_floor', 'fencing', 'flic_flac', 'golf', 'handstand', 'hit',
        'hug', 'jump', 'kick', 'kiss', 'laugh', 'pick', 'pour', 'pullup',
        'punch', 'push', 'pushup', 'ride_bike', 'ride_horse', 'run',
        'shake_hands', 'shoot_ball', 'shoot_bow', 'shoot_gun', 'sit',
        'situp', 'smile', 'smoke', 'somersault', 'stand', 'swing_baseball',
        'sword', 'sword_exercise', 'talk', 'throw', 'turn', 'walk', 'wave'
    ]
    
    def __init__(
        self,
        root_dir: str,
        annotation_path: str,
        split: str = 'train',
        split_id: int = 1,
        clip_len: int = 16,
        frame_interval: int = 1,
        image_size: Tuple[int, int] = (112, 112),
        transform: Optional[transforms.Compose] = None,
        mode: str = 'conv',
        strict_decode: bool = True,
        cache_dir: Optional[str] = None,
        use_cache: bool = True
    ):
        self.root_dir = root_dir
        self.annotation_path = annotation_path
        self.split = split
        self.split_id = split_id
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.image_size = image_size
        self.transform = transform
        self.mode = mode
        self.strict_decode = strict_decode
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        
        self.class_to_idx = {name: idx for idx, name in enumerate(self.CLASS_NAMES)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.CLASS_NAMES)}
        
        self.video_list = self._load_video_list()
        self.valid_indices = None
        self._build_valid_indices()
        
        if self.transform is None:
            self.transform = self._get_default_transform()
    
    def _load_video_list(self) -> List[Tuple[str, int]]:
        video_list = []
        
        for class_name in self.CLASS_NAMES:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            test_file = os.path.join(
                self.annotation_path,
                f'{class_name}_test_split{self.split_id}.txt'
            )
            
            if not os.path.exists(test_file):
                data_logger.warning(f"Annotation file not found: {test_file}")
                continue
            
            with open(test_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    
                    video_name = parts[0]
                    split_label = int(parts[1])
                    
                    if self.split == 'train' and split_label == 1:
                        continue
                    elif self.split == 'test' and split_label != 1:
                        continue
                    
                    video_path = os.path.join(class_name, video_name)
                    label = self.class_to_idx[class_name]
                    
                    video_list.append((video_path, label))
        
        return video_list
    
    def _get_cache_key(self):
        return generate_cache_key(
            'hmdb51',
            self.split,
            self.split_id,
            self.clip_len,
            self.frame_interval,
            hash(self.root_dir)
        )
    
    def _build_valid_indices(self):
        data_logger.info(f'Checking video files for HMDB51 {self.split} split...')
        
        cache_loaded = False
        if self.use_cache and self.cache_dir:
            cache_key = self._get_cache_key()
            cache_data = load_video_cache(self.cache_dir, cache_key)
            
            if cache_data is not None:
                valid_paths = set(cache_data.get('valid_video_paths', []))
                invalid_count = cache_data.get('invalid_count', 0)
                
                self.valid_indices = []
                for idx, (video_path, _) in enumerate(self.video_list):
                    if video_path in valid_paths:
                        self.valid_indices.append(idx)
                
                data_logger.info(
                    f'  Loaded from cache: Valid videos: {len(self.valid_indices)}, '
                    f'Invalid/Missing videos: {invalid_count}'
                )
                cache_loaded = True
        
        if not cache_loaded:
            self.valid_indices = []
            invalid_count = 0
            valid_video_paths = []
            
            total_videos = len(self.video_list)
            
            for idx, (video_path, _) in enumerate(self.video_list):
                full_path = os.path.join(self.root_dir, video_path)
                
                if idx % 100 == 0:
                    data_logger.debug(f'  Checking video {idx + 1}/{total_videos}: {video_path}')
                
                if os.path.exists(full_path):
                    try:
                        cap = cv2.VideoCapture(full_path)
                        if cap.isOpened():
                            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            if total_frames >= self.clip_len * self.frame_interval:
                                self.valid_indices.append(idx)
                                valid_video_paths.append(video_path)
                            else:
                                invalid_count += 1
                                data_logger.warning(
                                    f'  Video too short: {video_path} '
                                    f'(has {total_frames} frames, needs {self.clip_len * self.frame_interval})'
                                )
                            cap.release()
                        else:
                            invalid_count += 1
                            data_logger.warning(f'  Cannot open video: {video_path}')
                    except Exception as e:
                        invalid_count += 1
                        data_logger.warning(f'  Error checking video {video_path}: {e}')
                else:
                    invalid_count += 1
                    data_logger.warning(f'  Video not found: {full_path}')
            
            data_logger.info(f'  Valid videos: {len(self.valid_indices)}')
            data_logger.info(f'  Invalid/Missing videos: {invalid_count}')
            
            if self.use_cache and self.cache_dir:
                cache_data = {
                    'valid_video_paths': valid_video_paths,
                    'invalid_count': invalid_count,
                    'total_videos': total_videos,
                    'clip_len': self.clip_len,
                    'frame_interval': self.frame_interval,
                    'split': self.split,
                    'split_id': self.split_id
                }
                save_video_cache(self.cache_dir, self._get_cache_key(), cache_data)
    
    def _get_default_transform(self) -> transforms.Compose:
        if self.split == 'train':
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size[0] + 10, self.image_size[1] + 10)),
                transforms.RandomCrop(self.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(self.image_size),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def _load_video_frames(self, video_path: str) -> np.ndarray:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            if self.strict_decode:
                raise VideoDecodeError(f"Cannot open video: {video_path}")
            else:
                data_logger.warning(f"Cannot open video {video_path}, returning zeros")
                return np.zeros((self.clip_len, self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < self.clip_len * self.frame_interval:
            if self.strict_decode:
                cap.release()
                raise VideoDecodeError(
                    f"Video too short: {video_path} "
                    f"(has {total_frames} frames, needs {self.clip_len * self.frame_interval})"
                )
            else:
                frames = []
                for _ in range(self.clip_len):
                    ret, frame = cap.read()
                    if ret:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frames.append(frame)
                    else:
                        if frames:
                            frames.append(frames[-1].copy())
                        else:
                            frames.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8))
        else:
            try:
                start_frame = np.random.randint(0, total_frames - self.clip_len * self.frame_interval + 1)
            except ValueError:
                start_frame = 0
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            frames = []
            for i in range(self.clip_len):
                ret, frame = cap.read()
                if not ret:
                    if self.strict_decode:
                        cap.release()
                        raise VideoDecodeError(f"Failed to read frame {i} from: {video_path}")
                    else:
                        if frames:
                            frame = frames[-1].copy()
                        else:
                            frame = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
                else:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                frames.append(frame)
                
                for _ in range(self.frame_interval - 1):
                    cap.read()
        
        cap.release()
        
        while len(frames) < self.clip_len:
            if frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8))
        
        return np.array(frames[:self.clip_len])
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        actual_idx = self.valid_indices[idx]
        video_path, label = self.video_list[actual_idx]
        full_video_path = os.path.join(self.root_dir, video_path)
        
        try:
            frames = self._load_video_frames(full_video_path)
        except VideoDecodeError as e:
            data_logger.error(
                f"Video decode error at index {idx} ({video_path}): {e}"
            )
            raise RuntimeError(f"Video decode error at index {idx} ({video_path}): {e}")
        except Exception as e:
            data_logger.error(
                f"Unexpected error loading video at index {idx} ({video_path}): {e}"
            )
            raise
        
        if self.transform:
            transformed_frames = []
            for frame in frames:
                transformed_frame = self.transform(frame)
                transformed_frames.append(transformed_frame)
            
            clip = torch.stack(transformed_frames)
        else:
            clip = torch.from_numpy(frames).float()
        
        if self.mode == '3d':
            clip = clip.permute(1, 0, 2, 3)
        
        return clip, label


class HMDB51DataModule:
    def __init__(
        self,
        root_dir: str,
        annotation_path: str,
        split_id: int = 1,
        clip_len: int = 16,
        frame_interval: int = 1,
        image_size: Tuple[int, int] = (112, 112),
        batch_size: int = 8,
        num_workers: int = 4,
        mode: str = 'conv',
        val_split: float = 0.1,
        val_drop_last: bool = True,
        seed: int = 42,
        cache_dir: Optional[str] = None,
        use_cache: bool = True
    ):
        self.root_dir = root_dir
        self.annotation_path = annotation_path
        self.split_id = split_id
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.mode = mode
        self.val_split = val_split
        self.val_drop_last = val_drop_last
        self.seed = seed
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.train_indices = None
        self.val_indices = None
    
    def _split_train_validation(self, full_train_dataset):
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        class_to_indices = defaultdict(list)
        for idx, (_, label) in enumerate(full_train_dataset.video_list):
            if idx in full_train_dataset.valid_indices:
                class_to_indices[label].append(idx)
        
        train_indices = []
        val_indices = []
        
        for label, indices in class_to_indices.items():
            indices = sorted(indices)
            random.shuffle(indices)
            
            n_val = max(1, int(len(indices) * self.val_split))
            val_indices.extend(indices[:n_val])
            train_indices.extend(indices[n_val:])
        
        random.shuffle(train_indices)
        random.shuffle(val_indices)
        
        valid_idx_map = {v: i for i, v in enumerate(full_train_dataset.valid_indices)}
        self.train_indices = [valid_idx_map[idx] for idx in train_indices if idx in valid_idx_map]
        self.val_indices = [valid_idx_map[idx] for idx in val_indices if idx in valid_idx_map]
        
        data_logger.info(f'\nDataset split:')
        data_logger.info(f'  Training samples: {len(self.train_indices)}')
        data_logger.info(f'  Validation samples: {len(self.val_indices)}')
        
        return self.train_indices, self.val_indices
    
    def setup(self):
        data_logger.info('\n' + '='*60)
        data_logger.info('Setting up HMDB51 datasets...')
        data_logger.info('='*60)
        
        full_train_dataset = HMDB51Dataset(
            root_dir=self.root_dir,
            annotation_path=self.annotation_path,
            split='train',
            split_id=self.split_id,
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            image_size=self.image_size,
            mode=self.mode,
            strict_decode=True,
            cache_dir=self.cache_dir,
            use_cache=self.use_cache
        )
        
        self._split_train_validation(full_train_dataset)
        
        self.train_dataset = full_train_dataset
        self.val_dataset = full_train_dataset
        
        data_logger.info('\nLoading test dataset...')
        self.test_dataset = HMDB51Dataset(
            root_dir=self.root_dir,
            annotation_path=self.annotation_path,
            split='test',
            split_id=self.split_id,
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            image_size=self.image_size,
            mode=self.mode,
            strict_decode=False,
            cache_dir=self.cache_dir,
            use_cache=self.use_cache
        )
        data_logger.info(f'  Test samples: {len(self.test_dataset)}')
    
    def train_dataloader(self):
        if self.train_indices is None:
            raise RuntimeError("Dataset not setup. Call setup() first.")
        
        sampler = SubsetRandomSampler(self.train_indices)
        
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=robust_collate_fn
        )
    
    def val_dataloader(self):
        if self.val_indices is None:
            raise RuntimeError("Dataset not setup. Call setup() first.")
        
        sampler = torch.utils.data.SubsetRandomSampler(self.val_indices)
        
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=self.val_drop_last,
            collate_fn=robust_collate_fn
        )
    
    def test_dataloader(self):
        if self.test_dataset is None:
            raise RuntimeError("Dataset not setup. Call setup() first.")
        
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=robust_collate_fn
        )
