"""
Quick EDA for Churn_Modelling.csv:
- load the dataset
- report missing counts/percentages per column
- compute correlations of all encoded features with the target `Exited`
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


DATA_PATH = "Churn_Modelling.csv"
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30


tf.keras.utils.set_random_seed(SEED)


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
	df = pd.read_csv(path)
	return df


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
	total = df.isnull().sum()
	pct = (total / len(df)) * 100
	report = (
		pd.DataFrame({"missing": total, "missing_pct": pct})
		.sort_values("missing", ascending=False)
	)
	return report


def correlation_with_target(df: pd.DataFrame, target_col: str = "Exited") -> pd.DataFrame:
	if target_col not in df.columns:
		raise ValueError(f"Target column '{target_col}' not found.")

	work = df.copy()
	for col in ["RowNumber", "CustomerId", "Surname"]:
		if col in work.columns:
			work = work.drop(columns=col)

	if work[target_col].dtype == "object":
		work[target_col] = work[target_col].astype("category").cat.codes

	target = work[target_col]
	features = work.drop(columns=target_col)

	cat_cols = features.select_dtypes(include=["object", "category"]).columns
	features_enc = pd.get_dummies(features, columns=cat_cols, drop_first=True)

	corr = features_enc.corrwith(target)
	corr_df = (
		corr.sort_values(key=lambda s: s.abs(), ascending=False)
		.rename("correlation")
		.reset_index()
		.rename(columns={"index": "feature"})
	)
	return corr_df


def _encode_features(
	df: pd.DataFrame,
	target_col: str,
	selected_features: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
	work = df.copy()
	for col in ["RowNumber", "CustomerId", "Surname"]:
		if col in work.columns:
			work = work.drop(columns=col)

	if work[target_col].dtype == "object":
		work[target_col] = work[target_col].astype("category").cat.codes

	y = work[target_col].to_numpy(dtype=np.float32)
	features = work.drop(columns=target_col)
	cat_cols = features.select_dtypes(include=["object", "category"]).columns
	features_enc = pd.get_dummies(features, columns=cat_cols, drop_first=True)

	if selected_features is not None:
		missing = [f for f in selected_features if f not in features_enc.columns]
		if missing:
			raise ValueError(f"Encoded dataframe missing expected features: {missing}")
		features_enc = features_enc[selected_features]

	X = features_enc.to_numpy(dtype=np.float32)
	return X, y, list(features_enc.columns)


def _select_high_corr_features(
	corr_df: pd.DataFrame, threshold: float = 0.05, top_k: int = 20
) -> list[str]:
	filtered = corr_df.loc[corr_df["correlation"].abs() >= threshold]
	if filtered.empty:
		return []
	return filtered.head(top_k)["feature"].tolist()


def _build_binary_model(input_dim: int) -> keras.Model:
	inputs = keras.Input(shape=(input_dim,), name="features")
	norm = layers.Normalization()
	# Norm is adapted later on train data.
	x = norm(inputs)
	x = layers.Dense(64, activation="relu")(x)
	x = layers.Dropout(0.2)(x)
	x = layers.Dense(32, activation="relu")(x)
	out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

	model = keras.Model(inputs, out, name="churn_mlp")
	model.compile(
		optimizer=keras.optimizers.Adam(learning_rate=1e-3),
		loss="binary_crossentropy",
		metrics=["accuracy", keras.metrics.AUC(name="auc")],
	)
	return model, norm


def train_exit_model(df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
	selected = _select_high_corr_features(corr_df, threshold=0.05, top_k=20)
	if not selected:
		print("No features met correlation threshold; skipping model training.")
		return

	print(f"\nUsing {len(selected)} high-correlation features: {selected}")

	X, y, feature_names = _encode_features(df, target_col="Exited", selected_features=selected)

	rng = np.random.default_rng(SEED)
	idx = rng.permutation(len(X))
	X = X[idx]
	y = y[idx]

	n_train = int(0.7 * len(X))
	n_val = int(0.15 * len(X))
	n_test = len(X) - n_train - n_val

	X_train = X[:n_train]
	y_train = y[:n_train]
	X_val = X[n_train : n_train + n_val]
	y_val = y[n_train : n_train + n_val]
	X_test = X[n_train + n_val :]
	y_test = y[n_train + n_val :]

	model, norm = _build_binary_model(input_dim=X.shape[1])
	norm.adapt(X_train)

	def make_ds(features, labels, shuffle: bool) -> tf.data.Dataset:
		ds = tf.data.Dataset.from_tensor_slices((features, labels))
		if shuffle:
			ds = ds.shuffle(len(features), seed=SEED, reshuffle_each_iteration=True)
		ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
		return ds

	train_ds = make_ds(X_train, y_train, shuffle=True)
	val_ds = make_ds(X_val, y_val, shuffle=False)
	test_ds = make_ds(X_test, y_test, shuffle=False)

	callbacks = [
		keras.callbacks.EarlyStopping(monitor="val_auc", patience=5, restore_best_weights=True),
		keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
	]

	history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=0)
	print(f"Best val AUC: {max(history.history['val_auc']):.4f}")

	test_loss, test_acc, test_auc = model.evaluate(test_ds, verbose=0)
	print(f"Test - loss: {test_loss:.4f}, accuracy: {test_acc:.4f}, AUC: {test_auc:.4f}")


def main() -> None:
	df = load_dataset()
	print(f"Rows: {len(df)}, Columns: {df.shape[1]}")

	miss = missing_report(df)
	print("\nMissing values per column:")
	print(miss)

	corr_df = correlation_with_target(df, target_col="Exited")
	print("\nCorrelation of features with Exited (absolute sorted):")
	print(corr_df)

	train_exit_model(df, corr_df)


if __name__ == "__main__":
	main()
