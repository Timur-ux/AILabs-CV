from collections import defaultdict
from PIL import Image
from typing import Tuple
import os
import numpy as np
from torch import Tensor, permute
import torch.nn.functional as F
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, imageDir: str, maskDir: str, fileFilter: str, desiredShape: Tuple[int, int], maxImages: int | None = None, transform = None) -> None:
        self.imageDir = imageDir
        self.maskDir = maskDir
        self.transform = transform
        with open(fileFilter, "r") as file:
            self.imageFiles = list(map(lambda x: x.replace("\n", ""), file.readlines()))
        if maxImages is not None:
            self.imageFiles = self.imageFiles[:maxImages]

        self.classes = {0: 0}

        images = []
        masks = []
        for img in self.imageFiles:
            image = np.array(Image.open(os.path.join(self.imageDir, img + ".jpg")).convert("RGB"))
            maskRaw = np.array(Image.open(os.path.join(self.maskDir, img + ".png")).convert("L"), dtype=np.float32)
            localClasses = np.unique(maskRaw)
            localMasks = []
            for localClass in localClasses:
                if localClass not in self.classes:
                    self.classes[localClass] = len(self.classes)
                mask = maskRaw == localClass
                localMasks.append(np.where(mask, self.classes[localClass], 0))

            mask = np.sum(localMasks, axis=0)
            if self.transform:
                augmentations = self.transform(image=image, mask=mask)
                image = augmentations["image"]
                mask = augmentations["mask"]

            image = Tensor(image)
            mask = Tensor(mask)
            pad = [0, 0, 0, 0, 0, 0]
            if image.shape[0] < desiredShape[0]:
                pad[5] = desiredShape[0] - image.shape[0]
            if image.shape[1] < desiredShape[1]:
                pad[3] = desiredShape[1] - image.shape[1]
            if pad != [0, 0, 0, 0, 0, 0]:
                image = F.pad(image, pad, "constant", 0)
            pad = [0, 0, 0, 0]
            if mask.shape[0] < desiredShape[0]:
                pad[3] = desiredShape[0] - mask.shape[0]
            if mask.shape[1] < desiredShape[1]:
                pad[1] = desiredShape[1] - mask.shape[1]
            if pad != [0, 0, 0, 0]:
                mask = F.pad(mask, pad, "constant", 0)
            images.append(permute(image, [2, 0, 1])) # channels go first
            masks.append(mask)

        self.inveseClasses = {v: k for k, v in self.classes.items()}
        self.images = Tensor(np.array(images))
        self.masks = Tensor(np.array(masks))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        return self.images[index], self.masks[index]

    def maskToImage(self, mask):
        img = np.zeros_like(mask)
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                img[i, j] = self.inveseClasses[mask[i, j]]
        return img

    def NClasses(self) -> int:
        return len(self.classes)

