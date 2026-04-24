---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.17.3
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Анализ данных

Здесь приведены анализ данных датасета, составление загрузчика и выбор метрик

## Анализ датасета

```python
!ls dataset
```

Датасет состоит из "сырых" изображений в папке JPEGImages

```python
from collections import defaultdict
from PIL import Image

Image.open("./dataset/JPEGImages/2007_000032.jpg")
```
Классифицированных изображений в папке SegmentationClass

```python
from PIL import Image

Image.open("./dataset/SegmentationClass/2007_000032.png")
```

И распределение изображений по выборкам: train, val, trainval в папке ImageSets

```python
!ls ./dataset/ImageSets/Segmentation/
```

```python
!head ./dataset/ImageSets/Segmentation/*
```

В папке Annotations содержатся xml аннотации к каждому изображению, где хранятся bounding box'ы объектов соответствующих изображений(они не понадобятся)


## Описание датасета

```python
from typing import Tuple
import os
import numpy as np
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, imageDir: str, maskDir: str, fileFilter: str, transform = None) -> None:
        self.imageDir = imageDir
        self.maskDir = maskDir
        self.transform = transform
        with open(fileFilter, "r") as file:
            self.imageFiles = list(map(lambda x: x.replace("\n", ""), file.readlines()))
            self.images = []
            self.masks = []
        self.classes = {0: 0}

        for img in self.imageFiles:
            image = np.array(Image.open(os.path.join(self.imageDir, img + ".jpg")).convert("RGB"))
            maskRaw = np.array(Image.open(os.path.join(self.maskDir, img + ".png")).convert("L"), dtype=np.float32)
            localClasses = np.unique(maskRaw)
            masks = []
            for localClass in localClasses:
                if localClass not in self.classes:
                    self.classes[localClass] = len(self.classes)
                mask = maskRaw == localClass
                masks.append(np.where(mask, self.classes[localClass], 0))

            mask = np.sum(masks, axis=0)
            if self.transform:
                augmentations = self.transform(image=image, mask=mask)
                image = augmentations["image"]
                mask = augmentations["mask"]
            self.images.append(image)
            self.masks.append(mask)

            self.inveseClasses = {v: k for k, v in self.classes.items()}

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.images[index], self.masks[index]

    def maskToImage(self, mask):
        img = np.zeros_like(mask)
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                img[i, j] = self.inveseClasses[mask[i, j]]
        return img

dataset = SegmentationDataset("./dataset/JPEGImages/", "./dataset/SegmentationClass/", "./dataset/ImageSets/Segmentation/train.txt")
dataset
```

В целях улучшения производительности изображения загружаются сразу же, т.к. их не особо много

```python
!du -h -d0 ./dataset/SegmentationClass/
```

```python
print(len(dataset))
dataset[0]
```
Посмотрим на размеры изображений
```python
from collections import defaultdict
shapes = defaultdict(int)
for i in range(len(dataset)):
	shapes[dataset[i][0].shape] += 1

shapes
```

Видно, что изображения лежат в пределах 500х500 пикселей, так что в дальнейшем надо будет расширить эти изображения до указанного размера
Посмотрим на распределение классов

```python
img, mask = dataset[0]

np.unique(mask)
```

```python
import PIL.Image
from io import BytesIO
import IPython.display
import numpy as np
def ShowArray(a, fmt='png'):
    a = np.uint8(a)
    f = BytesIO()
    PIL.Image.fromarray(a).save(f, fmt)
    IPython.display.display(IPython.display.Image(data=f.getvalue()))

ShowArray(img)
```

```python
ShowArray(dataset.maskToImage(mask))
```

## Выбор метрик

В качестве метрики я выбрал коэффициенты Джаккарда (Jaccard coefficients). Т.к. они наиболее распространены и интуитивно понятны


```python
img.shape, mask.shape
```
