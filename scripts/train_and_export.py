"""
train_and_export.py — WearOS TinyML Benchmark (IEEE Sensors Letters)

Trains four classifiers on the FallTL dataset (LW sensor — left forearm / wrist)
and exports each as a .tflite model ready for deployment via the benchmark server.

Dataset
-------
FallTL (DOI: https://doi.org/10.5281/zenodo.17552449)
Sensor placement used: LW (Left Forearm / Wrist) — same position as a smartwatch.
Original sampling rate: 200 Hz.  Downsampled to 50 Hz (factor 4) before windowing.

File format: flat directory of CSV files.
  ADL files  : D<nn>_LW_<subject>.csv  — no Label column; entire file = one ADL class
  Fall files : F<nn><dir>_LW_<subject>.csv — has Label column (S / Pre-I / Post-I / R)
  Files where LW appears in the fall-direction code (e.g. F01LW_BW_n.csv) are skipped;
  only files where LW is the body-part field (second underscore-separated token) are used.

Binary labels
  D* → 0  (ADL — activities of daily living)
  F* → 1  (Fall)

Split strategy (subject-based, no window leakage)
  ADL  : subjects 1–64 → train,  subjects 65–81 → test
  Fall : subjects 1–20 → train,  subjects 21–26 → test
  Split is applied at the FILE level before windowing to prevent any window
  from a single recording appearing in both train and test sets.

Preprocessing — FFT models (dense_nn, random_forest, mobilenet_1d)
-------------------------------------------------------------------
  1. Downsample 200 Hz → 50 Hz (take every 4th row)
  2. Sliding window: 125 samples × 6 axes (2.5 s), stride 62 (50 % overlap)
  3. Real DFT of N=125 samples per axis → 63 complex bins
     numpy.fft.rfft: rfft(x) for len(x)=125 gives 125//2+1=63 complex values
  4. Log spectrum: np.log(np.abs(X) + 1e-10)
  5. Concatenate 6 axes → 378-float feature vector (6 × 63)
  Axis order: [ax, ay, az, gx, gy, gz]

Preprocessing — RAW_SEQUENCE models (lstm, tcn)
-----------------------------------------------
  Same sliding window (125 × 6), no FFT.
  Model input shape: (1, 125, 6)

Usage
-----
  pip install -r requirements.txt
  python train_and_export.py --dataset ../FallTL --server http://192.168.1.X:3000
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import requests
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ─── Constants ────────────────────────────────────────────────────────────────

ORIGINAL_HZ       = 200
TARGET_HZ         = 50
DOWNSAMPLE_FACTOR = ORIGINAL_HZ // TARGET_HZ   # 4

WINDOW_SIZE  = 125                              # 2.5 s @ 50 Hz
STRIDE       = WINDOW_SIZE // 2                 # 50 % overlap = 62 samples
NUM_AXES     = 6                                # ax, ay, az, gx, gy, gz
FFT_BINS     = WINDOW_SIZE // 2 + 1            # rfft of N=125 → 63 bins
FFT_FEATURES = NUM_AXES * FFT_BINS             # 378
RAW_FEATURES = WINDOW_SIZE * NUM_AXES          # 750
RANDOM_SEED  = 42
OUTPUT_DIR   = "exported_models"

# Subject-based train/test split boundaries
ADL_TEST_FROM  = 65    # ADL subjects 65–81  → test  (~20 %)
FALL_TEST_FROM = 21    # Fall subjects 21–26 → test  (~23 %)


# ─── Dataset loading ──────────────────────────────────────────────────────────

def _subject_number(fname: str) -> int:
    """Extract the subject/trial number from the filename (last underscore token)."""
    return int(fname.split("_")[-1].replace(".csv", ""))


def _is_lw_sensor(fname: str) -> bool:
    """
    Returns True only when LW is the body-part code (second underscore token).
    Skips files where LW appears in the fall-direction code, e.g. F01LW_BW_n.csv.
    """
    parts = fname.split("_")
    return len(parts) >= 2 and parts[1] == "LW"


def load_falltl(directory: str):
    """
    Loads FallTL LW-sensor CSV files from a flat directory.
    Returns X_fft (N,378), X_raw (N,125,6), y (N,) and split masks train/test.

    Downsamples 200 Hz → 50 Hz, then applies a 125-sample sliding window
    with 62-sample stride (50 % overlap).  Split is subject-based (file-level).
    """
    X_fft_tr, X_raw_tr, y_tr = [], [], []
    X_fft_te, X_raw_te, y_te = [], [], []
    skipped = 0

    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".csv") or "_LW_" not in fname:
            continue
        if not _is_lw_sensor(fname):
            continue

        if fname.startswith("D"):
            label = 0
            subject = _subject_number(fname)
            is_test = subject >= ADL_TEST_FROM
        elif fname.startswith("F"):
            label = 1
            subject = _subject_number(fname)
            is_test = subject >= FALL_TEST_FROM
        else:
            continue

        try:
            df = pd.read_csv(os.path.join(directory, fname),
                             usecols=["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"])
        except Exception:
            skipped += 1
            continue

        data = df.values.astype(np.float32)
        data = data[::DOWNSAMPLE_FACTOR]        # 200 Hz → 50 Hz

        if len(data) < WINDOW_SIZE:
            skipped += 1
            continue

        for start in range(0, len(data) - WINDOW_SIZE + 1, STRIDE):
            window = data[start : start + WINDOW_SIZE]  # (125, 6)
            fft_feat = _fft_features(window)
            if is_test:
                X_fft_te.append(fft_feat)
                X_raw_te.append(window)
                y_te.append(label)
            else:
                X_fft_tr.append(fft_feat)
                X_raw_tr.append(window)
                y_tr.append(label)

    if skipped:
        print(f"  Skipped {skipped} files (too short or unreadable)")

    return (
        np.array(X_fft_tr), np.array(X_raw_tr), np.array(y_tr, dtype=np.int32),
        np.array(X_fft_te), np.array(X_raw_te), np.array(y_te,  dtype=np.int32),
    )


def _fft_features(window: np.ndarray) -> np.ndarray:
    """
    Compute the 378-float FFT feature vector for one (125, 6) window.
    Matches the Kotlin Preprocessor.realDFT implementation exactly:
      numpy.fft.rfft(x) for len(x)=125  →  63 complex values
      log(|X| + 1e-10) per bin
    """
    feats = []
    for axis in range(NUM_AXES):
        spectrum = np.fft.rfft(window[:, axis])        # (63,) complex128
        log_mag  = np.log(np.abs(spectrum) + 1e-10)    # (63,) float64
        feats.append(log_mag)
    return np.concatenate(feats).astype(np.float32)    # (378,)


# ─── TFLite helpers ───────────────────────────────────────────────────────────

def keras_to_tflite(model: tf.keras.Model, filename: str,
                    static_input_shape: list | None = None) -> bytes:
    """
    Dynamic-range quantisation + export to .tflite; writes to OUTPUT_DIR.

    static_input_shape — if provided (e.g. [1, 125, 6]), variables are first frozen
    via convert_variables_to_constants_v2, then converted with from_concrete_functions.
    This pins the batch dimension to 1 (required for GPU/NNAPI) AND eliminates all
    READ_VARIABLE ops by substituting each one with a Const node that embeds the
    weight value directly in the flatbuffer. Both GPU (Mali-G68) and NNAPI crash
    with read_variable.cc:67 if any READ_VARIABLE op remains.

    from_keras_model (used when static_input_shape is None) preserves the Keras
    dynamic batch signature [-1, ...] even when allocate_tensors() resolves it to
    [1, ...] at runtime — the delegate checks the signature, not the allocated
    shape, so it refuses. Always pass static_input_shape for on-device inference.
    """
    if static_input_shape is not None:
        # Freeze all tf.Variable → tf.constant BEFORE creating the converter.
        # from_concrete_functions and from_saved_model can both leave READ_VARIABLE
        # ops in the flatbuffer; convert_variables_to_constants_v2 eliminates them
        # by substituting each ReadVariable with a Const node that embeds the value.
        # This is required for GPU (Mali-G68) and NNAPI, which do not support the
        # READ_VARIABLE op (read_variable.cc:67 "variable != nullptr was not true").
        @tf.function(input_signature=[tf.TensorSpec(static_input_shape, tf.float32)])
        def _serve(x):
            return model(x, training=False)

        frozen_fn = convert_variables_to_constants_v2(_serve.get_concrete_function())
        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [frozen_fn], model
        )
    else:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()

    out_path = os.path.join(OUTPUT_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    kb = len(tflite_bytes) / 1024
    tag = f"static batch=1, {kb:.1f} KB" if static_input_shape else f"{kb:.1f} KB"
    print(f"  Saved {filename}  ({tag})")
    return tflite_bytes


def validate_tflite(tflite_bytes: bytes, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """
    Run TFLite Interpreter in Python to measure post-quantisation accuracy.
    X_test shape may be (N,378), (N,125,6), or (N,378,1).
    """
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp  = interp.get_input_details()[0]
    outp = interp.get_output_details()[0]
    print(f"  TFLite input  shape : {inp['shape']}")
    print(f"  TFLite output shape : {outp['shape']}")

    preds = []
    for sample in X_test:
        data = sample.reshape(inp["shape"]).astype(np.float32)
        interp.set_tensor(inp["index"], data)
        interp.invoke()
        prob = interp.get_tensor(outp["index"])[0]
        preds.append(int(np.argmax(prob)))

    acc = accuracy_score(y_test, preds)
    print(f"  Post-quantisation accuracy : {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["adl", "fall"], digits=4))
    return acc


# ─── Model training ───────────────────────────────────────────────────────────

def train_dense_nn(X_tr, y_tr, X_te, y_te):
    print("\n[1/4] dense_nn — Dense(64) → Dense(32) → Dense(2, softmax)  input=(378,)")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FFT_FEATURES,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(2,  activation="softmax"),
    ], name="dense_nn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=40, batch_size=32, validation_split=0.1, verbose=0)
    _, pre_acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"  Pre-quantisation accuracy  : {pre_acc:.4f}")
    tflite_bytes = keras_to_tflite(model, "dense_nn.tflite",
                                   static_input_shape=[1, FFT_FEATURES])
    validate_tflite(tflite_bytes, X_te, y_te)
    return tflite_bytes


def train_random_forest(X_tr, y_tr, X_te, y_te):
    """
    Trains a RandomForestClassifier and exports it to TFLite via knowledge distillation.
    Direct conversion (onnx-tf, skl2onnx) not used — tensorflow-addons unavailable for
    Python >= 3.12.
    """
    print("\n[2/4] random_forest — RandomForestClassifier(n_estimators=100, max_depth=10)")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)

    rf_acc_tr = accuracy_score(y_tr, rf.predict(X_tr))
    rf_acc_te = accuracy_score(y_te, rf.predict(X_te))
    print(f"  RF train accuracy          : {rf_acc_tr:.4f}")
    print(f"  RF test  accuracy          : {rf_acc_te:.4f}  ← original forest baseline")
    print("  Exporting via knowledge distillation…")

    probs_tr = rf.predict_proba(X_tr).astype(np.float32)

    proxy = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FFT_FEATURES,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(2,  activation="softmax"),
    ], name="random_forest_proxy")
    proxy.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    proxy.fit(X_tr, probs_tr, epochs=50, batch_size=32, validation_split=0.1, verbose=0)
    _, proxy_acc = proxy.evaluate(X_te, tf.keras.utils.to_categorical(y_te, 2), verbose=0)
    print(f"  Proxy test accuracy        : {proxy_acc:.4f}")

    tflite_bytes = keras_to_tflite(proxy, "random_forest.tflite",
                                   static_input_shape=[1, FFT_FEATURES])
    validate_tflite(tflite_bytes, X_te, y_te)
    return tflite_bytes


def train_lstm(X_raw_tr, y_tr, X_raw_te, y_te):
    """
    LSTM with unroll=False (dynamic graph).
    LiteRT 1.0.1 supports dynamic LSTM via its built-in LSTM op.
    With WINDOW_SIZE=125, unroll=True would produce a 125x larger static graph
    (~380 KB) — impractical for TinyML. unroll=False is used instead;
    if TFLite conversion fails, the model is skipped and noted in the paper.
    """
    print("\n[2/4] lstm — LSTM(32) → Dense(2, softmax)  input=(125,6)")
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(32, input_shape=(WINDOW_SIZE, NUM_AXES), unroll=False),
        tf.keras.layers.Dense(2, activation="softmax"),
    ], name="lstm")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_raw_tr, y_tr, epochs=40, batch_size=32, validation_split=0.1, verbose=0)
    _, pre_acc = model.evaluate(X_raw_te, y_te, verbose=0)
    print(f"  Pre-quantisation accuracy  : {pre_acc:.4f}")

    try:
        tflite_bytes = keras_to_tflite(model, "lstm.tflite",
                                       static_input_shape=[1, WINDOW_SIZE, NUM_AXES])
        validate_tflite(tflite_bytes, X_raw_te, y_te)
        return tflite_bytes
    except Exception as e:
        print(f"  TFLite conversion failed: {e}")
        print("  Retrying with unroll=True (larger model, static graph)…")
        model2 = tf.keras.Sequential([
            tf.keras.layers.LSTM(32, input_shape=(WINDOW_SIZE, NUM_AXES), unroll=True),
            tf.keras.layers.Dense(2, activation="softmax"),
        ], name="lstm_unrolled")
        model2.compile(optimizer="adam",
                       loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model2.set_weights(model.get_weights())
        tflite_bytes = keras_to_tflite(model2, "lstm.tflite",
                                       static_input_shape=[1, WINDOW_SIZE, NUM_AXES])
        validate_tflite(tflite_bytes, X_raw_te, y_te)
        return tflite_bytes


def train_tcn(X_raw_tr, y_tr, X_raw_te, y_te):
    """
    Temporal Convolutional Network with stacked dilated causal convolutions.
    Input shape: (125, 6) — raw IMU sequence, same as LSTM.

    Architecture:
      4 × Conv1D(32, kernel=3, causal padding, dilations [1,2,4,8])
      → GlobalAveragePooling1D → Dense(2, softmax)

    Receptive field: 1 + (kernel_size-1) × sum(dilations)
                   = 1 + 2 × (1+2+4+8) = 31 timesteps = 0.62 s @ 50 Hz

    Key distinction from LSTM: the TFLite graph contains only CONV_2D + PAD ops —
    no WHILE control-flow operator — so the Mali-G68 GPU delegate is expected to be
    available (LSTM fails because WHILE is not supported by the Mali-G68 driver).

    Key distinction from mobilenet_1d: operates on the raw time-domain sequence
    (not FFT features), uses standard (not depthwise-separable) convolutions with
    explicit temporal dilation, and the receptive field grows exponentially with depth.
    """
    print("\n[3/4] tcn — Conv1D(32,k3,d1→2→4→8, causal) → GAP → Dense(2)  "
          f"input=({WINDOW_SIZE},{NUM_AXES})  RF=31 timesteps")

    inputs = tf.keras.Input(shape=(WINDOW_SIZE, NUM_AXES))
    x = tf.keras.layers.Conv1D(
        32, kernel_size=3, dilation_rate=1,
        padding="causal", activation="relu"
    )(inputs)
    x = tf.keras.layers.Conv1D(
        32, kernel_size=3, dilation_rate=2,
        padding="causal", activation="relu"
    )(x)
    x = tf.keras.layers.Conv1D(
        32, kernel_size=3, dilation_rate=4,
        padding="causal", activation="relu"
    )(x)
    x = tf.keras.layers.Conv1D(
        32, kernel_size=3, dilation_rate=8,
        padding="causal", activation="relu"
    )(x)
    x       = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model   = tf.keras.Model(inputs, outputs, name="tcn")

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_raw_tr, y_tr, epochs=40, batch_size=32, validation_split=0.1, verbose=0)
    _, pre_acc = model.evaluate(X_raw_te, y_te, verbose=0)
    print(f"  Pre-quantisation accuracy  : {pre_acc:.4f}")
    tflite_bytes = keras_to_tflite(model, "tcn.tflite",
                                   static_input_shape=[1, WINDOW_SIZE, NUM_AXES])
    validate_tflite(tflite_bytes, X_raw_te, y_te)
    return tflite_bytes


def train_mobilenet_1d(X_tr, y_tr, X_te, y_te):
    print("\n[4/4] mobilenet_1d — DepthwiseConv1D(3) → Conv1D(32,1) → GAP → Dense(2)  input=(378,1)")
    inputs  = tf.keras.Input(shape=(FFT_FEATURES, 1))
    x       = tf.keras.layers.DepthwiseConv1D(3, padding="same", activation="relu")(inputs)
    x       = tf.keras.layers.Conv1D(32, 1, activation="relu")(x)
    x       = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model   = tf.keras.Model(inputs, outputs, name="mobilenet_1d")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    X_tr_3d = X_tr[..., np.newaxis]    # (N, 378, 1)
    X_te_3d = X_te[..., np.newaxis]
    model.fit(X_tr_3d, y_tr, epochs=40, batch_size=32, validation_split=0.1, verbose=0)
    _, pre_acc = model.evaluate(X_te_3d, y_te, verbose=0)
    print(f"  Pre-quantisation accuracy  : {pre_acc:.4f}")
    tflite_bytes = keras_to_tflite(model, "mobilenet_1d.tflite",
                                   static_input_shape=[1, FFT_FEATURES, 1])
    validate_tflite(tflite_bytes, X_te_3d, y_te)
    return tflite_bytes


# ─── test_vector.json ─────────────────────────────────────────────────────────

def export_test_vector(X_raw_te: np.ndarray, y_te: np.ndarray, server_url: str):
    """
    Exports the first test window as test_vector.json and POSTs to the server.
    PreprocessorValidator.kt downloads this to verify that the Kotlin DFT pipeline
    produces the same 378-float vector as the Python numpy.fft.rfft pipeline.
    """
    idx    = 0
    window = X_raw_te[idx]          # (125, 6) float32
    label  = "fall" if y_te[idx] == 1 else "adl"

    vector = {
        "modelName":           "dense_nn",
        "raw":                 window.flatten().tolist(),      # 750 floats
        "features_fft":        _fft_features(window).tolist(), # 378 floats
        "features_raw":        window.flatten().tolist(),      # 750 floats
        "expected_label":      label,
        "expected_confidence": 0.0,
    }

    out_path = os.path.join(OUTPUT_DIR, "test_vector.json")
    with open(out_path, "w") as f:
        json.dump(vector, f, indent=2)
    print(f"\nExported test_vector.json → {out_path}")
    print(f"  Sample label: {label}  |  raw[0:6] = {window[0].tolist()}")
    print(f"  features_fft[0:4] = {_fft_features(window)[:4].tolist()}")

    if server_url:
        try:
            r = requests.post(f"{server_url}/benchmark/test_vector",
                              json=vector, timeout=10)
            r.raise_for_status()
            print(f"  Uploaded to {server_url}/benchmark/test_vector  ✓")
        except Exception as exc:
            print(f"  Upload failed (kept locally): {exc}")

    return vector


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train and export TinyML models for WearOS benchmark (FallTL dataset)"
    )
    parser.add_argument(
        "--dataset",
        default=os.path.join(os.path.dirname(__file__), "..", "FallTL"),
        help="Path to FallTL flat directory containing D*_LW_*.csv and F*_LW_*.csv files"
    )
    parser.add_argument(
        "--server",
        default="http://192.168.1.100:3000",
        help="Benchmark server base URL (empty string to skip upload)"
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        print(f"ERROR: dataset directory not found: {args.dataset}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load dataset ─────────────────────────────────────────────────────────
    print(f"Loading FallTL dataset from: {args.dataset}")
    print(f"  Downsample: {ORIGINAL_HZ} Hz → {TARGET_HZ} Hz (factor {DOWNSAMPLE_FACTOR})")
    print(f"  Window: {WINDOW_SIZE} samples = {WINDOW_SIZE/TARGET_HZ:.1f} s, stride {STRIDE}")

    X_fft_tr, X_raw_tr, y_tr, X_fft_te, X_raw_te, y_te = load_falltl(args.dataset)

    print(f"\nTrain: {len(y_tr)} windows — fall: {(y_tr==1).sum()}, adl: {(y_tr==0).sum()}")
    print(f"Test : {len(y_te)} windows — fall: {(y_te==1).sum()}, adl: {(y_te==0).sum()}")
    print(f"FFT feature shape : {X_fft_tr.shape}")
    print(f"RAW sequence shape: {X_raw_tr.shape}")

    # ── Train and export ──────────────────────────────────────────────────────
    # Model order: FFT-input models first, then RAW_SEQUENCE models.
    # random_forest was replaced by tcn (see train_random_forest() — kept for reference).
    train_dense_nn(X_fft_tr, y_tr, X_fft_te, y_te)
    train_lstm(X_raw_tr, y_tr, X_raw_te, y_te)
    train_tcn(X_raw_tr, y_tr, X_raw_te, y_te)
    train_mobilenet_1d(X_fft_tr, y_tr, X_fft_te, y_te)

    # ── Export test vector ────────────────────────────────────────────────────
    export_test_vector(X_raw_te, y_te, args.server)

    print(f"\nAll models exported to ./{OUTPUT_DIR}/")

    # ── Upload models to server ───────────────────────────────────────────────
    if args.server:
        model_configs = [
            ("dense_nn",     "FFT_FEATURES"),
            ("lstm",         "RAW_SEQUENCE"),
            ("tcn",          "RAW_SEQUENCE"),
            ("mobilenet_1d", "FFT_FEATURES"),
        ]
        print("\nUploading models to server…")
        for model_name, preprocess_mode in model_configs:
            tflite_path = os.path.join(OUTPUT_DIR, f"{model_name}.tflite")
            if not os.path.exists(tflite_path):
                print(f"  {model_name}  ✗  (file not found)")
                continue
            try:
                with open(tflite_path, "rb") as f:
                    r = requests.post(
                        f"{args.server}/benchmark/model",
                        files={"file": (f"{model_name}.tflite", f,
                                        "application/octet-stream")},
                        data={"modelName": model_name,
                              "preprocessMode": preprocess_mode},
                        timeout=30
                    )
                r.raise_for_status()
                print(f"  {model_name}  ✓")
            except Exception as exc:
                print(f"  {model_name}  ✗  ({exc})")


if __name__ == "__main__":
    main()
