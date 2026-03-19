"""
Dense MLP training script for classifying date fruit varieties from extracted image features.

Workflow (mirrors the rice classifier flow, adapted for tabular ARFF data):
1) Parse the Date_Fruit_Datasets ARFF file of 34 morphological/color features.
2) Shuffle and split into train/val/test (80/10/10).
3) Normalize features and train a small feedforward network with callbacks.
4) Evaluate on a held-out test set and save the best model.

Citation requirement: see Date_Fruit_Datasets/Date_Fruit_Datasets_Citation_Request.txt.
"""

import os
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import mixed_precision

# Paths and hyperparameters
DATA_PATH = "Date_Fruit_Datasets/Date_Fruit_Datasets.arff"
BATCH_SIZE = 32
VAL_SPLIT = 0.2  # split for combined val+test; we later half-split into val and test
SEED = 42
BASE_LR = 1e-3
EPOCHS = 30
BEST_WEIGHTS = "date_fruit_best.keras"
FULL_MODEL = "date_fruit_saved_model.keras"


# Fix all RNGs for reproducibility.
tf.keras.utils.set_random_seed(SEED)


def select_device() -> str:
	"""Pick GPU (Mac M-series or other) if available; fall back to CPU."""

	gpus = tf.config.list_physical_devices("GPU")
	if gpus:
		gpu_info = tf.config.experimental.get_device_details(gpus[0]) or {}
		name = gpu_info.get("device_name", "GPU")
		print(f"Using GPU: {name}")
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


def _parse_arff(path: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
	"""Minimal ARFF parser tailored to the date fruit dataset."""

	feature_names: List[str] = []
	class_names: List[str] = []
	rows: List[Tuple[List[float], str]] = []
	in_data = False

	with open(path, "r", encoding="utf-8") as f:
		for raw_line in f:
			line = raw_line.strip()
			if not line or line.startswith("%"):
				continue

			lower = line.lower()
			if lower.startswith("@data"):
				in_data = True
				continue

			if not in_data:
				if lower.startswith("@attribute"):
					parts = line.split(None, 2)
					if len(parts) < 3:
						continue

					name = parts[1]
					attr_body = parts[2]

					if attr_body.startswith("{") and attr_body.endswith("}"):
						class_names = [cls.strip() for cls in attr_body.strip("{}").split(",")]
					else:
						feature_names.append(name)
				continue

			values = [part.strip() for part in line.split(",")]
			if not values:
				continue

			if not class_names:
				raise ValueError("Class names not parsed before data section.")

			expected_cols = len(feature_names) + 1
			if len(values) != expected_cols:
				raise ValueError(
					f"Expected {expected_cols} columns, got {len(values)} in line: {line}"
				)

			features = [float(val) for val in values[:-1]]
			label = values[-1]
			rows.append((features, label))

	X = np.asarray([r[0] for r in rows], dtype=np.float32)
	label_to_idx = {name: i for i, name in enumerate(class_names)}
	y = np.asarray([label_to_idx[r[1]] for r in rows], dtype=np.int64)
	return X, y, feature_names, class_names


def make_datasets(
	data_path: str = DATA_PATH,
	batch_size: int = BATCH_SIZE,
	val_split: float = VAL_SPLIT,
	seed: int = SEED,
):
	"""Load ARFF data, split into train/val/test, and build tf.data pipelines."""

	X, y, feature_names, class_names = _parse_arff(data_path)

	rng = np.random.default_rng(seed)
	indices = rng.permutation(len(X))
	X = X[indices]
	y = y[indices]

	valtest_size = max(2, int(len(X) * val_split))
	val_size = valtest_size // 2
	test_size = valtest_size - val_size
	train_size = len(X) - val_size - test_size
	if train_size <= 0:
		raise ValueError("Dataset too small after requested splits.")

	train_X = X[:train_size]
	train_y = y[:train_size]
	val_X = X[train_size : train_size + val_size]
	val_y = y[train_size : train_size + val_size]
	test_X = X[train_size + val_size :]
	test_y = y[train_size + val_size :]

	normalizer = layers.Normalization()
	normalizer.adapt(train_X)

	def to_dataset(features, labels, shuffle: bool):
		ds = tf.data.Dataset.from_tensor_slices((features, labels))
		if shuffle:
			ds = ds.shuffle(len(features), seed=seed, reshuffle_each_iteration=True)
		ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
		return ds

	train_ds = to_dataset(train_X, train_y, shuffle=True)
	val_ds = to_dataset(val_X, val_y, shuffle=False)
	test_ds = to_dataset(test_X, test_y, shuffle=False)

	return train_ds, val_ds, test_ds, normalizer, class_names, feature_names


def build_model(num_features: int, num_classes: int, normalizer: layers.Normalization):
	"""Construct a small MLP classifier for tabular features."""

	inputs = keras.Input(shape=(num_features,), name="features")
	x = normalizer(inputs)
	x = layers.Dense(128, activation="relu")(x)
	x = layers.Dropout(0.3)(x)
	x = layers.Dense(64, activation="relu")(x)
	x = layers.Dropout(0.2)(x)
	outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

	model = keras.Model(inputs, outputs, name="date_fruit_mlp")
	model.compile(
		optimizer=keras.optimizers.Adam(learning_rate=BASE_LR),
		loss="sparse_categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model


def train_model(model, train_ds, val_ds, callbacks):
	return model.fit(
		train_ds,
		validation_data=val_ds,
		epochs=EPOCHS,
		callbacks=callbacks,
	)


def evaluate_on_test(model, test_ds, class_names: List[str]):
	loss, acc = model.evaluate(test_ds, verbose=0)
	print(f"Test accuracy: {acc:.4f}, loss: {loss:.4f}")

	y_true, y_pred = [], []
	for batch_features, batch_labels in test_ds:
		preds = model.predict(batch_features, verbose=0)
		y_true.extend(batch_labels.numpy().tolist())
		y_pred.extend(tf.argmax(preds, axis=1).numpy().tolist())

	cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(class_names))
	print("Confusion matrix (rows=true, cols=pred):")
	print(cm.numpy())


def main():
	os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
	device = select_device()

	train_ds, val_ds, test_ds, normalizer, class_names, feature_names = make_datasets()
	print(f"Classes: {class_names}")
	print(f"Using {len(feature_names)} features: {feature_names}")

	with tf.device(device):
		model = build_model(
			num_features=len(feature_names),
			num_classes=len(class_names),
			normalizer=normalizer,
		)
		callbacks = [
			keras.callbacks.ModelCheckpoint(
				filepath=BEST_WEIGHTS,
				save_best_only=True,
				monitor="val_accuracy",
				mode="max",
			),
			keras.callbacks.EarlyStopping(
				monitor="val_accuracy", patience=8, restore_best_weights=True
			),
			keras.callbacks.ReduceLROnPlateau(
				monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
			),
		]

		print("Training date fruit classifier...")
		train_model(model, train_ds, val_ds, callbacks)
		evaluate_on_test(model, test_ds, class_names)

		model.save(FULL_MODEL)
		print(
			f"Saved best checkpoint to {BEST_WEIGHTS} and full model to {FULL_MODEL}"
		)


if __name__ == "__main__":
	main()
