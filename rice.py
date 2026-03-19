"""
CNN training script for classifying rice varieties.

Workflow
1) Load images from Rice_Image_Dataset with a train/val/test split.
2) Apply light augmentation and EfficientNetB0 feature extractor.
3) Train head layers, then optionally fine-tune upper backbone layers.
4) Evaluate on a held-out test set and save the best model.

Citation requirement: see Rice_Image_Dataset/Rice_Citation_Request.txt.
"""

import os
from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import mixed_precision


# Paths and hyperparameters
DATA_DIR = "Rice_Image_Dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.2  # split for combined val+test; we later half-split into val and test
SEED = 42
BASE_LR = 1e-3
FINE_TUNE_LR = 1e-4
EPOCHS_HEAD = 15
EPOCHS_FINE_TUNE = 10
BEST_WEIGHTS = "rice_cnn_best.keras"
FINE_TUNE_AT = 200  # freeze all layers before this index when fine-tuning


tf.keras.utils.set_random_seed(SEED)


def select_device() -> str:
	"""Pick GPU (Mac M-series or other) if available; fall back to CPU."""

	gpus = tf.config.list_physical_devices("GPU")
	if gpus:
		gpu_info = tf.config.experimental.get_device_details(gpus[0]) or {}
		name = gpu_info.get("device_name", "GPU")
		print(f"Using GPU: {name}")
		# On many GPUs, enabling memory growth is helpful; not required on MPS.
		try:
			for gpu in gpus:
				tf.config.experimental.set_memory_growth(gpu, True)
		except Exception:
			pass

		# Enable mixed precision for speed on Apple Silicon/GPUs.
		mixed_precision.set_global_policy("mixed_float16")
		return "/GPU:0"

	print("No GPU detected; using CPU.")
	mixed_precision.set_global_policy("float32")
	return "/CPU:0"


# Data augmentation pipeline kept modest to preserve grain texture cues.
data_augmentation = keras.Sequential(
	[
		layers.RandomFlip("horizontal"),
		layers.RandomRotation(0.05),
		layers.RandomZoom(0.1),
		layers.RandomTranslation(0.05, 0.05),
		layers.RandomContrast(0.1),
	],
	name="augmentation",
)


def make_datasets(
	data_dir: str = DATA_DIR,
	img_size: Tuple[int, int] = IMG_SIZE,
	batch_size: int = BATCH_SIZE,
	val_split: float = VAL_SPLIT,
	seed: int = SEED,
):
	"""Create train/val/test datasets from folder-per-class structure."""

	train_ds = keras.preprocessing.image_dataset_from_directory(
		data_dir,
		validation_split=val_split,
		subset="training",
		seed=seed,
		image_size=img_size,
		batch_size=batch_size,
	)

	class_names = train_ds.class_names

	valtest_ds = keras.preprocessing.image_dataset_from_directory(
		data_dir,
		validation_split=val_split,
		subset="validation",
		seed=seed,
		image_size=img_size,
		batch_size=batch_size,
	)

	valtest_size = tf.data.experimental.cardinality(valtest_ds).numpy()
	if valtest_size < 2:
		raise ValueError("Validation split too small to create val/test sets.")

	half = valtest_size // 2
	val_ds = valtest_ds.take(half)
	test_ds = valtest_ds.skip(half)

	autotune = tf.data.AUTOTUNE
	train_ds = train_ds.prefetch(autotune)
	val_ds = val_ds.prefetch(autotune)
	test_ds = test_ds.prefetch(autotune)

	return train_ds, val_ds, test_ds, class_names


def build_model(num_classes: int):
	"""Construct EfficientNetB0 backbone with a small classification head."""

	base_model = keras.applications.EfficientNetB0(
		include_top=False,
		weights="imagenet",
		input_shape=IMG_SIZE + (3,),
	)
	base_model.trainable = False

	inputs = keras.Input(shape=IMG_SIZE + (3,))
	x = data_augmentation(inputs)
	x = keras.applications.efficientnet.preprocess_input(x)
	x = base_model(x, training=False)
	x = layers.GlobalAveragePooling2D()(x)
	x = layers.Dropout(0.25)(x)
	outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

	model = keras.Model(inputs, outputs, name="rice_cnn")
	model.compile(
		optimizer=keras.optimizers.Adam(learning_rate=BASE_LR),
		loss="sparse_categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model, base_model


def train_head(model, train_ds, val_ds, callbacks):
	return model.fit(
		train_ds,
		validation_data=val_ds,
		epochs=EPOCHS_HEAD,
		callbacks=callbacks,
	)


def fine_tune(model, base_model, train_ds, val_ds, callbacks):
	base_model.trainable = True
	for layer in base_model.layers[:FINE_TUNE_AT]:
		layer.trainable = False

	model.compile(
		optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
		loss="sparse_categorical_crossentropy",
		metrics=["accuracy"],
	)

	return model.fit(
		train_ds,
		validation_data=val_ds,
		epochs=EPOCHS_FINE_TUNE,
		callbacks=callbacks,
	)


def evaluate_on_test(model, test_ds, class_names):
	loss, acc = model.evaluate(test_ds, verbose=0)
	print(f"Test accuracy: {acc:.4f}, loss: {loss:.4f}")

	y_true, y_pred = [], []
	for batch_images, batch_labels in test_ds:
		preds = model.predict(batch_images, verbose=0)
		y_true.extend(batch_labels.numpy().tolist())
		y_pred.extend(tf.argmax(preds, axis=1).numpy().tolist())

	cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(class_names))
	print("Confusion matrix (rows=true, cols=pred):")
	print(cm.numpy())


def main():
	device = select_device()

	train_ds, val_ds, test_ds, class_names = make_datasets()
	print(f"Classes: {class_names}")

	with tf.device(device):
		model, base_model = build_model(num_classes=len(class_names))
		callbacks = [
			keras.callbacks.ModelCheckpoint(
				filepath=BEST_WEIGHTS,
				save_best_only=True,
				monitor="val_accuracy",
				mode="max",
			),
			keras.callbacks.EarlyStopping(
				monitor="val_accuracy", patience=5, restore_best_weights=True
			),
			keras.callbacks.ReduceLROnPlateau(
				monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
			),
		]

		print("Training classification head...")
		train_head(model, train_ds, val_ds, callbacks)
		evaluate_on_test(model, test_ds, class_names)

		print("Fine-tuning upper backbone layers...")
		fine_tune(model, base_model, train_ds, val_ds, callbacks)
		evaluate_on_test(model, test_ds, class_names)

		model.save("rice_cnn_saved_model.keras")
		print(
			f"Saved best checkpoint to {BEST_WEIGHTS} and full model to rice_cnn_saved_model.keras"
		)


if __name__ == "__main__":
	os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
	main()
