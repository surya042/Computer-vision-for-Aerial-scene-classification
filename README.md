# Aerial_Landscapes_Classification

In this repository, we explore the classification of aerial landscape images from the Aerial_Landscapes dataset, which contains images across 15 categories (e.g., Agriculture, Airport, River). Five distinct methods are implemented to classify these images, combining traditional machine learning and deep learning approaches. The methods include feature extraction with traditional classifiers (HOG + SVM, SIFT + Random Forest, MobileNetV2 + SVM) and end-to-end deep learning models (DenseNet-121, ResNet-50 with Standard and AugMix augmentations). Additionally, we evaluate model robustness against adversarial attacks using the Fast Gradient Sign Method (FGSM).

### Requirements

To run the code, install the following Python libraries:

- torch==2.6.0
- torchvision==0.21.0
- tensorflow==2.16.2
- scikit-learn==1.4.2
- scikit-image==0.24.0
- opencv-python==4.11.0.86
- numpy==1.26.4
- matplotlib==3.9.2
- pillow==10.4.0
- joblib==1.4.2
- seaborn==0.13.2
- tqdm==4.66.5

**Hardware Notes**:
- The code supports Apple Silicon (MPS) acceleration for PyTorch-based methods. If MPS is unavailable, it defaults to CPU.

### Model Description

The project implements five classification methods, each with different feature extraction and classification strategies. Below is a summary of the models and their performance on the Aerial_Landscapes test set (20% of the dataset, approximately 160 images per class):

| Model                | Description                                      | Parameters | Data Augmentation | Precision | Recall | F1-Score | Accuracy | Adversarial Accuracy | Training Time (s) | Test Time (s) |
|----------------------|--------------------------------------------------|------------|-------------------|-----------|--------|----------|----------|---------------------|-------------------|---------------|
| HOG + SVM (RBF)      | HOG features with SVM (RBF kernel)               | ~0.5M (features) | None | 0.4981 | 0.4954 | 0.4885 | 0.4954 | - | ~240              | ~60           |
| SIFT + RF            | SIFT with BoW (100 visual words) + Random Forest | ~0.1M (features) | None | 0.6113 | 0.6225 | 0.6130 | 0.6225 | - | ~240              | ~60           |
| MobileNetV2 + SVM    | MobileNetV2 features + SVM (RBF)                 | ~3.5M (MobileNetV2) | None | 0.9372 | 0.9364 | 0.9366 | 0.9364 | - | ~290              | ~70           |
| DenseNet-121         | Fine-tuned DenseNet-121                          | ~7.0M | RandomResizedCrop, HorizontalFlip | 0.9754 | 0.9757 | 0.9755 | 0.9758 | - | ~2900             | ~700          |
| ResNet-50 (Standard) | Fine-tuned ResNet-50                             | ~23.5M | RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter | 0.9797 | 0.9796 | 0.9796 | 0.9796 | 0.2888 | ~2900             | ~700          |
| ResNet-50 (AugMix)   | Fine-tuned ResNet-50 with AugMix                 | ~23.5M | AugMix, RandomResizedCrop, HorizontalFlip | 0.9755 | 0.9750 | 0.9749 | 0.9742 | 0.3267 | ~2900             | ~700          |

**Notes**:
- **Parameters**: Approximate for feature extractors or total trainable parameters for deep learning models.
- **Training Time**: Total time for training (e.g., 20 epochs for ResNet-50) on an Apple M4 (MPS) or equivalent CPU/GPU setup.
- **Test Time**: Time to evaluate the test set (~2400 images).
- **Adversarial Accuracy**: Evaluated under FGSM attack (ε=0.03) for ResNet-50 models only.
- The performance metrics (Precision, Recall, F1-Score, Accuracy) are macro-averaged across classes.
- Training times are approximate and depend on hardware (e.g., MPS vs. CPU vs. GPU).

**Training Process**:
- **HOG + SVM**: Features extracted using HOG (8x8 cells, 2x2 blocks, 9 orientations), trained with C=1.0.
- **SIFT + RF**: SIFT features clustered into 100 visual words using MiniBatchKMeans, Random Forest with 100 trees.
- **MobileNetV2 + SVM**: Features extracted from pre-trained MobileNetV2 (avg pooling), scaled with StandardScaler, SVM with C=1.0.
- **DenseNet-121**: Fine-tuned for 20 epochs, Adam optimizer (lr=0.001), ReduceLROnPlateau scheduler (patience=3).
- **ResNet-50 (Standard/AugMix)**: Fine-tuned for 20 epochs, Adam optimizer (lr=0.0001), with standard or AugMix augmentation.

### How to Run

The code is contained in a single Jupyter notebook (`AlexNetv2.ipynb`) with inline comments explaining the functionality. Ensure the Aerial_Landscapes dataset is available at the specified `DATA_DIR` path (default: `/Users/mrunal/iCloud Drive (Archive)/Documents/9517-CV/9517-CV/Project/Aerial_Landscapes`).

#### Directory Structure

- AlexNetv2/
- ├── data/
- │   └── Aerial_Landscapes/
- ├── AlexNetv2.ipynb
- ├── hog_svm_samples.png
- ├── sift_rf_samples.png
- └── README.md
- └── requirements.txt

#### Steps to Run
1. **Setup Environment**:
   - Install the required libraries listed above using the provided requirements.txt file.
     ```
     pip install -r requirements.txt
     ```

2. **Prepare Dataset**:
   - Ensure the Aerial_Landscapes dataset is organized with subfolders for each class (e.g., `Aerial_Landscapes/Agriculture/`, `Aerial_Landscapes/Airport/`).
   - Update `DATA_DIR` in the notebook.

3. **Run the Notebook**:
   - Open the Jupyter notebook:
     ```
     jupyter notebook AlexNetv2.ipynb
     ```
   - Execute the cells sequentially to:
     - **Method 1: HOG + SVM**: Extracts HOG features and trains an SVM classifier. Outputs metrics, confusion matrix, and sample predictions (`hog_svm_samples.png`).
     - **Method 2: SIFT + Random Forest**: Computes SIFT features with BoW and trains a Random Forest classifier. Outputs metrics, confusion matrix, and sample predictions (`sift_rf_samples.png`).
     - **Method 3: MobileNetV2 + SVM**: Extracts features using MobileNetV2 and trains an SVM classifier. Outputs metrics and confusion matrix.
     - **Method 4: DenseNet-121**: Fine-tunes DenseNet-121 and saves the best model to `best_model.pth`. Outputs training curves, metrics, and confusion matrix.
     - **Method 5: ResNet-50 (Standard and AugMix)**: Trains two ResNet-50 models (Standard and AugMix) and saves them to `resnet50_gradcam_Standard ResNet-50.pth` and `resnet50_gradcam_AugMix ResNet-50.pth`. Outputs training curves, metrics, confusion matrices, and adversarial evaluation.

4. **Evaluate Adversarial Robustness** (Method 5 only):
   - The ResNet-50 section includes FGSM attack evaluation (ε=0.03). Run the relevant cell to get adversarial accuracies.

#### Notes
- **Dataset Access**: The Aerial_Landscapes dataset is not included in this repository. Users must provide the dataset at the specified `DATA_DIR`.
- **Performance**: Deep learning methods (DenseNet-121, ResNet-50) require significant computational resources. Use MPS or GPU for faster training.
- **Visualization**: Sample predictions and confusion matrices are generated for each method. Training curves are plotted for DenseNet-121 and ResNet-50.

### External Libraries and Attribution
The project uses the following external libraries:
- **PyTorch & Torchvision**: For deep learning models (DenseNet-121, ResNet-50) and data loading.
- **TensorFlow/Keras**: For MobileNetV2 feature extraction.
- **scikit-learn**: For traditional classifiers (SVM, Random Forest) and metrics.
- **scikit-image**: For HOG feature extraction.
- **OpenCV**: For SIFT feature extraction and image processing.
- **NumPy, Matplotlib, Seaborn, PIL, Joblib, TQDM**: For data processing, visualization, and parallel computing.

All code for feature extraction, model training, and evaluation was written by the project authors, with reliance on these libraries for standard algorithms and utilities. The FGSM attack implementation is adapted from common adversarial attack frameworks in PyTorch.

### Limitations
- **Traditional Methods**: HOG and SIFT methods perform poorly due to the complexity of aerial images, which contain varied textures and perspectives compared to simpler datasets.
- **Adversarial Robustness**: ResNet-50 models show significantly reduced accuracy under FGSM attacks, though AugMix improves robustness slightly.
- **Dataset Variability**: The Aerial_Landscapes dataset may include noisy or mislabeled images, affecting model performance.
- **Computational Cost**: Deep learning models require significant time and resources, especially without a high-end GPU.

For further details, refer to the inline comments in the Jupyter notebook.