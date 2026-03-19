<Goal>
ANN-based solutions for three assignments:
- Q1: Classify rice varieties and date fruit varieties.
- Q2: Predict customer churn via ANN.
- Q3: Classify motorbike brand and detect helmet use (YOLO), extendable to displacement/cc when data is available.

## Environment
- Python 3.9+; tested with TensorFlow 2.21.0. GPU or Apple Silicon/MPS is recommended; scripts auto-detect GPUs and enable mixed precision when available.
- Suggested setup (or reuse the existing `env/`):
  ```bash
  python -m venv env
  source env/bin/activate
  pip install -U pip
  pip install tensorflow tensorflow-metal pandas scikit-learn matplotlib ultralytics
  ```
- All training scripts live at the repo root and save Keras or YOLO weights locally.

## Q1a: Rice Variety Classification (CNN)
- Data: folder-organized JPGs under `Rice_Image_Dataset/` (Arborio, Basmati, Ipsala, Jasmine, Karacadag). Citation requirement in `Rice_Image_Dataset/Rice_Citation_Request.txt`.
- Script: [rice.py](rice.py)
- Pipeline: 80/20 split -> val/test half-split; light augmentation; EfficientNetB0 backbone (ImageNet weights) with frozen base; train head 15 epochs then fine-tune top layers 10 epochs with callbacks (checkpoint, early stop, LR reduction).
- Outputs: `rice_cnn_best.keras` (best val acc), `rice_cnn_saved_model.keras` (full fine-tuned model), confusion matrices printed after each phase.
- Run:
  ```bash
  python rice.py
  ```

## Q1b: Date Fruit Classification (ANN on ARFF)
- Data: `Date_Fruit_Datasets/Date_Fruit_Datasets.arff` (34 morphological/color features). Citation requirement in `Date_Fruit_Datasets/Date_Fruit_Datasets_Citation_Request.txt`.
- Script: [date_fruit.py](date_fruit.py)
- Pipeline: custom ARFF parser -> shuffle -> 80/10/10 train/val/test; feature normalization; MLP (128-64 with dropout) trained 30 epochs with checkpoint, early stop, LR reduction.
- Outputs: `date_fruit_best.keras` (best val acc), `date_fruit_saved_model.keras` (full model), confusion matrix on test split.
- Run:
  ```bash
  python date_fruit.py
  ```

## Q2: Customer Churn Prediction/Analysis (ANN)
- Data: place `Churn_Modelling.csv` in repo root.
- Script: [churn_analysis.py](churn_analysis.py)
- EDA: missing-value report; correlation of encoded features with target `Exited`; drops RowNumber/CustomerId/Surname; one-hot encodes categoricals.
- Modeling: select up to 20 features with |corr| >= 0.05; MLP with normalization + Dense 64/32 + dropout; train 30 epochs with early stopping and LR reduction; reports best val AUC and test metrics (loss/accuracy/AUC).
- Run:
  ```bash
  python churn_analysis.py
  ```
- Notes: requires pandas (install via `pip install pandas` if missing).

## Q3: Motorbike Brand Classifier and Helmet Detector

### Brand classifier (EfficientNet)
- Data: `Motorbikes/` folder-per-class (e.g., honda, suzuki, yamaha). Swap/add folders to cover more brands or cc categories.
- Script: [motorbike_detection.py](motorbike_detection.py)
- Pipeline: 80/20 split -> val/test half-split; augmentation; EfficientNetB0 head training (12 epochs) then fine-tune (10 epochs) with callbacks.
- Outputs: `motorbike_best.keras` (best val acc), `motorbike_saved_model.keras` (full model), confusion matrices after head and fine-tune phases.
- Run:
  ```bash
  python motorbike_detection.py
  ```

### Helmet detector (YOLOv8)
- Data: `helmet_dataset/annotations/*.xml` (Pascal VOC) and `helmet_dataset/images/*.png|*.jpg`.
- Script: [helmet_detection.py](helmet_detection.py)
- Pipeline: convert VOC -> YOLO labels; split 90/10 train/val; train YOLOv8s for 50 epochs at 640 px, batch 16; saves runs under `helmet_runs/` and dataset at `helmet_yolo/`.
- Run:
  ```bash
  python helmet_detection.py
  ```
- Notes: installs ultralytics via the environment setup above; adjust `EPOCHS`, `IMG_SIZE`, or `MODEL_WEIGHTS` inside the script as needed.

## Dataset Links
- Rice: https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
- Date fruits (NU-Dates): https://www.muratkoklu.com/datasets/
- Customer churn example: https://www.kaggle.com/datasets/filippoo/deep-learning-az-ann
- Motorbikes: https://www.kaggle.com/datasets/memohsinali/motorbikes-dataset
- Helmet detection: https://www.kaggle.com/datasets/andrewmvd/helmet-detection

## Tips and extension ideas
- Training slower on CPU? Lower `BATCH_SIZE` or image size, or train on GPU.
- Overfitting? Increase augmentation/dropout or fine-tune fewer layers (`FINE_TUNE_AT` in the CNN scripts).
- Underfitting? Fine-tune deeper, add epochs, or widen the MLP layers.
- To add cc-level classification, create subfolders per cc class in `Motorbikes/` and update `FINE_TUNE_AT`/epochs if classes increase.
