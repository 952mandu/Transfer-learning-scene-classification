# Transfer Learning for Scene Classification

DSCI 552 final project: classifying images of seven scenes (buildings, desert, forest, glacier, mountain, sea, street) using four ImageNet-pretrained networks as frozen feature extractors, with Keras and TensorFlow.

## Approach

- **Data:** 16,034 training and 3,400 test images in 7 roughly balanced classes. A stratified 20% of each class in the training set is held out for validation. Labels are one-hot encoded, and images are resized to 240×240 and cropped to 224×224.
- **Transfer learning:** ResNet50, ResNet101, EfficientNetB0, and VGG16 are frozen, and the output of each network's penultimate layer is used as the image's feature vector. (Keras has no ResNet100, so ResNet101 is used.)
- **Augmentation:** random crop, horizontal flip, rotation, zoom, translation, and contrast, applied only to training images.
- **Classifier:** dense layer with ReLU and L2 regularization → batch normalization → 20% dropout → softmax, trained with Adam and categorical cross-entropy.
- **Training:** up to 50 epochs with early stopping on validation loss (at least 20 epochs), keeping the weights with the lowest validation loss. Mixed precision on a Colab T4 GPU.

## Results (test set, macro-averaged)

| Model | Precision | Recall | F1 | AUC (one-vs-rest) | Training time |
|---|---|---|---|---|---|
| ResNet101 | **0.934** | **0.934** | **0.934** | **0.996** | 48.8 min |
| EfficientNetB0 | 0.931 | 0.932 | 0.931 | 0.995 | **14.8 min** |
| ResNet50 | 0.930 | 0.932 | 0.931 | 0.995 | 31.0 min |
| VGG16 | 0.902 | 0.900 | 0.900 | 0.992 | 30.6 min |

ResNet101, ResNet50, and EfficientNetB0 perform almost identically (within about 0.3 F1 points), so no model clearly outperforms the others. VGG16 is about 3 points behind. EfficientNetB0 is the most efficient choice, training more than three times faster than ResNet101. Training F1 is only about 2 points above test F1, so overfitting is mild. Full training, validation, and test metrics and the learning curves are in the notebook.

## How to run

1. Open `final_project.ipynb` in Google Colab and select a GPU runtime (**Runtime → Change runtime type → T4 GPU**).
2. Put the data in Google Drive under `MyDrive/DSCI 552/`: `seg_test.zip` and a `seg_train/` folder with one zip per class. The data is not included in this repository.
3. Run all cells. Training all four models takes about 2 hours on a T4 GPU; results for each model are saved to Drive, so an interrupted run resumes where it stopped.

**Requirements:** TensorFlow 2.x with Keras 3, scikit-learn, NumPy, pandas, Matplotlib (all preinstalled in Colab).
