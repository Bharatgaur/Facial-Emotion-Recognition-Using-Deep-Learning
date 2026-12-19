# Measured results (FER-2013, 7 classes)

Measured on 18-19 Dec 2026 by retraining all three models on a Colab T4 GPU with the fixed
augmentation (see src/augmentation.py) and evaluating on the 7,066 validation images.

## Data
- Train: 28,821 images. Validation: 7,066 images.
- There is NO separate test set. The validation set was also used to pick the best epoch,
  so these numbers are slightly optimistic. Each model was trained once (no seed control).

## Results (validation set)

| Model | Accuracy | Macro F1 | Parameters | Training time (T4) |
|---|---|---|---|---|
| Custom CNN (best epoch 54 of 60) | 60.26% | 0.56 | 1,770,215 | about 16 min |
| MobileNetV2 (15 head + 20 fine-tune epochs) | 51.97% | 0.47 | 2,588,743 | about 60 min |
| VGG16 (15 head + 20 fine-tune epochs) | 51.26% | 0.45 | 15,112,519 | about 35 min |

The small custom CNN scored highest. The pretrained models were not better on these
48x48 images in this setup; they were still improving slowly at the end of training.
Baseline for reference: always predicting "happy" gives 25.8%.

## Custom CNN, per-class F1
angry 0.486, disgust 0.453, fear 0.390, happy 0.835, neutral 0.581, sad 0.469, surprise 0.705.
Disgust: recall 0.568, precision 0.377 (only 111 validation images).

The accuracy was reproduced on a CPU laptop (60.26%) from the same saved model.

## Known limits
- FER-2013 labels are noisy; fear, sad and angry are often confused.
- The model was trained on 48x48 grayscale tight face crops. Webcam photos are a different
  kind of image (domain shift), so live predictions are less reliable than the validation number.
- The apps now crop the largest detected face (Haar cascade) before predicting.
- Mild anger was often shown as neutral in a live webcam test.

## Files
- custom_cnn_history.json: per-epoch loss and accuracy of the custom CNN run.
- Full training logs (about 6 MB, progress bars) are kept outside the repo.