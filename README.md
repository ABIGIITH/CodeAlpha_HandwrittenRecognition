# CodeAlpha_HandwrittenRecognition

Machine Learning Internship, Task 3: **Handwritten Character Recognition**.

## Objective
Identify handwritten digits (MNIST) or letters (EMNIST) from 28x28 grayscale images.

## Approach
- Convolutional Neural Network: two blocks of Conv, BatchNorm, MaxPool and Dropout, followed by a dense classifier
- Light data augmentation (small rotation and zoom)
- EarlyStopping and ReduceLROnPlateau callbacks
- Evaluation: test accuracy, per-class report, confusion matrix, misclassified examples

## Run it
```bash
pip install tensorflow numpy matplotlib scikit-learn
python handwritten_recognition.py            # MNIST digits
pip install tensorflow-datasets
python handwritten_recognition.py --emnist   # EMNIST letters
```

## Results
Fill in after you run it (MNIST typically reaches about 99% test accuracy). Outputs go to `outputs/`: training curves, confusion matrix, misclassified images and the saved model.

## Extension idea
Combine the CNN with a sequence model (CRNN) to recognise whole words.
