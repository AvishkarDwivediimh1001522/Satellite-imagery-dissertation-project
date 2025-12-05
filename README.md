# Satellite-imagery-dissertation-project
This is a open source data set taken from dubai dataset where we can get the 2 types of images tile and mask image by using them we can process the whole satellite imagery for making the prediction about the spatio temporal mapping
dataset link : https://www.kaggle.com/datasets/humansintheloop/semantic-segmentation-of-aerial-imagery/data

## Steps follows to make the prediction model for dubai dataset of their satellite imagery

### Part 1: Satellite Imagery Data Preparation

This phase focuses on transforming raw satellite data (tiles and masks) into a structured format suitable for training deep learning models.

#### 1. Image Loading & Patching
The process begins by reading large satellite images and their corresponding masks.
* **Patching:** Large images are sliced into smaller `256x256` pixel patches.
* **Benefit:** This approach optimizes memory usage and significantly increases the number of available training samples.

#### 2. Preprocessing
* **Normalization:** The pixel values of the image patches are scaled using `MinMaxScaler`. This ensures input features are within a standard range, facilitating stable model convergence.

#### 3. Mask Labeling
Original RGB mask images are converted into a single-channel format containing numerical labels.
* **Mapping:** Each pixel is assigned an integer (0-5) representing a specific class:
    * Water
    * Land
    * Road
    * Building
    * Vegetation
    * Unlabeled

#### 4. Categorical Encoding
* **One-Hot Encoding:** The single-channel integer masks are converted into a categorical (one-hot encoded) format. This dimension expansion is essential for the model's output layer to handle multi-class semantic segmentation.

#### 5. Train-Test Split
* The complete dataset of images and corresponding mask patches is divided into **training** and **testing** sets to ensure the model can be evaluated on unseen data.


### Part 2: Deep Learning Model Architecture & Setup

This section details the design and configuration of the deep learning model used for semantic segmentation.

#### 1. Model Architecture
We construct a custom U-Net-like Convolutional Neural Network (`multi_unet_model`).


[Image of U-Net architecture diagram]

* **Structure:** This architecture is highly effective for segmentation as it incorporates:
    * **Encoder:** Captures high-level contextual information.
    * **Decoder:** Restores spatial resolution to ensure accurate pixel-level classification.
* **Reference:** [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/)

#### 2. Evaluation Metrics
Model performance is monitored using key segmentation metrics:
* **Jaccard Coefficient (IoU):** The primary metric (`jaccard_coef`), measuring the overlap between the predicted segmentation and the ground truth.
* **Accuracy:** Standard pixel-wise accuracy is also tracked.

#### 3. Loss Function
To optimize learning, a sophisticated hybrid loss function is employed using the `segmentation_models` library.
* **Composition:** Combines `DiceLoss` and `CategoricalFocalLoss`.
* **Purpose:** This combination effectively addresses common satellite imagery challenges, specifically **class imbalance** (e.g., vast land areas vs. small buildings).

#### 4. Model Compilation
The model is compiled to prepare for the training phase, specifying:
* **Optimizer:** `adam`
* **Loss:** The combined `total_loss` function defined above.
* **Metrics:** The metrics to be monitored during training epochs.


### Part 3: Model Training, Evaluation, and Prediction

The final phase of the project focuses on training the configured U-Net model, evaluating its effectiveness, and demonstrating its predictive capabilities on satellite imagery.

#### 1. Model Training
The U-Net model is trained using the prepared training data (`X_train`, `y_train`).
* **Process:** The training runs for multiple epochs with real-time monitoring on a separate validation set (`X_test`, `y_test`).
* **Callbacks:** Custom callbacks (`PlotLossEx`) are integrated to visualize training progress—specifically Loss and IoU (Intersection over Union)—dynamically as the model learns.

#### 2. Performance Visualization
Post-training, we generate plots to visualize the model's history and learning curve.
* **Metrics:** Graphs illustrate changes in **Training Loss**, **Validation Loss**, **Training Jaccard Coefficient**, and **Validation Jaccard Coefficient** over every epoch.
* **Analysis:** These plots are used to identify overfitting or underfitting and assess the model's generalization ability.

#### 3. Prediction & Result Comparison
Once trained, the model performs pixel-wise classification on new, unseen test images. To validate performance visually, we display a side-by-side comparison containing:
1.  **Input:** The random test image.
2.  **Ground Truth:** The actual segmentation mask.
3.  **Prediction:** The model's predicted segmentation mask.



#### 4. Model Saving
The fully trained model is serialized and saved to `satellite_segmentation_full.h5`. This ensures the model allows for immediate deployment or reuse without the need for retraining.
