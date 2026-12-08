
# CNN Experiment Results

Model: ImageNet-pretrained ResNet-18
Dataset: Cholec80
Validation fold: 0
Training frames: 2,000
Validation frames: 500
Epochs: 3
Device: Apple MPS

## Results

| Experiment | Learning Rate | Validation mAP | Mean F1 |
|---|---|---|---|
| Frozen backbone | 0.0001 | 0.2880 | 0.2218 |
| Full fine-tuning | 0.00001 | 0.5257 | 0.2654 |

## Observations

- Full fine-tuning produced higher validation mAP than training only the classification head.
- Grasper and Hook had the highest average precision.
- Rare tools, especially Scissors, were harder to recognize.
- F1 was calculated with a fixed threshold of 0.5.
- The learning rate also differed between experiments, so the improvement cannot be attributed entirely to unfreezing the backbone.

## Limitations

These are preliminary results from a small frame sample.
Only validation fold 0 was used.
The held-out test surgeries (41–80) were not evaluated.
