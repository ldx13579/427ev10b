import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from typing import List, Tuple, Optional


class UCF101Dataset(Dataset):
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
        mode: str = 'conv'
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

        self.class_to_idx = self._load_class_indices()
        self.video_list = self._load_video_list()

        if self.transform is None:
            self.transform = self._get_default_transform()

    def _load_class_indices(self) -> dict:
        class_path = os.path.join(self.annotation_path, 'classInd.txt')
        class_to_idx = {}
        with open(class_path, 'r') as f:
            for line in f:
                idx, class_name = line.strip().split()
                class_to_idx[class_name] = int(idx) - 1
        return class_to_idx

    def _load_video_list(self) -> List[Tuple[str, int]]:
        if self.split == 'train':
            list_file = os.path.join(
                self.annotation_path,
                f'trainlist0{self.split_id}.txt'
            )
        else:
            list_file = os.path.join(
                self.annotation_path,
                f'testlist0{self.split_id}.txt'
            )

        video_list = []
        with open(list_file, 'r') as f:
            for line in f:
                if self.split == 'train':
                    video_path, label = line.strip().split()
                    label = int(label) - 1
                else:
                    video_path = line.strip()
                    class_name = video_path.split('/')[0]
                    label = self.class_to_idx[class_name]
                
                video_list.append((video_path, label))

        return video_list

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
        frames = []
        
        if not cap.isOpened():
            print(f"Warning: Cannot open video {video_path}")
            return np.zeros((self.clip_len, self.image_size[0], self.image_size[1], 3), dtype=np.uint8)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < self.clip_len * self.frame_interval:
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
            start_frame = np.random.randint(0, total_frames - self.clip_len * self.frame_interval + 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            for i in range(self.clip_len):
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame)
                else:
                    if frames:
                        frames.append(frames[-1].copy())
                    else:
                        frames.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8))
                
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
        return len(self.video_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        video_path, label = self.video_list[idx]
        full_video_path = os.path.join(self.root_dir, video_path)
        
        frames = self._load_video_frames(full_video_path)
        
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


class UCF101DataModule:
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
        mode: str = 'conv'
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

        self.train_dataset = None
        self.val_dataset = None

    def setup(self):
        self.train_dataset = UCF101Dataset(
            root_dir=self.root_dir,
            annotation_path=self.annotation_path,
            split='train',
            split_id=self.split_id,
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            image_size=self.image_size,
            mode=self.mode
        )

        self.val_dataset = UCF101Dataset(
            root_dir=self.root_dir,
            annotation_path=self.annotation_path,
            split='test',
            split_id=self.split_id,
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            image_size=self.image_size,
            mode=self.mode
        )

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )