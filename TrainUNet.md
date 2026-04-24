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


```python
from src.dataset import SegmentationDataset
datasetTrain = SegmentationDataset("./dataset/JPEGImages/", "./dataset/SegmentationClass/", "./dataset/ImageSets/Segmentation/train.txt", (500, 500), 10)
datasetValidate = SegmentationDataset("./dataset/JPEGImages/", "./dataset/SegmentationClass/", "./dataset/ImageSets/Segmentation/val.txt", (500, 500), 10)
```

```python
from torch.utils.data import DataLoader

dataloaderTrain = DataLoader(datasetTrain, batch_size=64, shuffle=True)
dataloaderValidate = DataLoader(datasetValidate, batch_size=64, shuffle=False)
```

```python
import segmentation_models_pytorch as smp

model = smp.Unet(classes=datasetTrain.NClasses())
```

```python
from torch.optim import SGD
optimizer = SGD(model.parameters(), lr=0.001, momentum=0.9)
```

```python
from torch.nn import CrossEntropyLoss
lossFN = CrossEntropyLoss()

def trainEpoch(epochIndex, tbWriter):
    runningLoss = 0.
    lastLoss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(dataloaderTrain):
        # Every data instance is an input + label pair
        inputs, labels = data

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        outputs = model(inputs)

        # Compute the loss and its gradients
        outputs = outputs.to(torch.int64)
        labels = labels.to(torch.int64)
        loss = lossFN(outputs, labels)
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report
        runningLoss += loss.item()
        if i % 100 == 99:
            lastLoss = runningLoss / 100 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, lastLoss))
            tbX = epochIndex * len(dataloaderTrain) + i + 1
            tbWriter.add_scalar('Loss/train', lastLoss, tbX)
            runningLoss = 0.

    return lastLoss
```

```python
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import torch

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter('runs/fashion_trainer_{}'.format(timestamp))
epochNumber = 0

EPOCHS = 5

bestVloss = 1_000_000.

for epoch in range(EPOCHS):
    print('EPOCH {}:'.format(epochNumber + 1))

    model.train(True)
    avgLoss = trainEpoch(epochNumber, writer)


    runningVloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population
    # statistics for batch normalization.
    model.eval()

    # Disable gradient computation and reduce memory consumption.
    with torch.no_grad():
        for i, vdata in enumerate(dataloaderValidate):
            vinputs, vlabels = vdata
            voutputs = model(vinputs)
            vloss = lossFN(voutputs, vlabels)
            runningVloss += vloss

    avgVloss = runningVloss / (len(dataloaderValidate) + 1)
    print('LOSS train {} valid {}'.format(avgLoss, avgVloss))

    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avgLoss, 'Validation' : avgVloss },
                    epochNumber + 1)
    writer.flush()

    # Track best performance, and save the model's state
    if avgVloss < bestVloss:
        bestVloss = avgVloss
        model_path = 'model_{}_{}'.format(timestamp, epochNumber)
        torch.save(model.state_dict(), model_path)

    epochNumber += 1
```




