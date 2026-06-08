"""
generate_tcn_variants.py — Crossover GPU/CPU latency experiment

Generates TCN variants scaled by channel width to find the MAC crossover point
where GPU-Mali latency equals CPU-A78 latency on the Exynos W1000.

Architecture for every variant (identical to the production TCN except width):
    Input: (1, 125, 6)  — raw IMU window, RAW_SEQUENCE
    Conv1D(W, k=3, dilation=1, causal, relu)
    Conv1D(W, k=3, dilation=2, causal, relu)
    Conv1D(W, k=3, dilation=4, causal, relu)
    Conv1D(W, k=3, dilation=8, causal, relu)
    GlobalAveragePooling1D()
    Dense(2, softmax)

MAC formula (analytic, consistent with TFLite op count):
    MACs = 125×3×6×W  +  3×(125×3×W×W)  +  W×2
         = 1125×W²  +  2252×W

Target widths (initial coarse pass):
    W= 9  → ~111k MACs
    W=20  → ~495k MACs
    W=41  → ~1.98M MACs

The script:
  1. Builds each Keras model (untrained weights — latency only, accuracy irrelevant)
  2. Freezes variables and converts to TFLite INT8 (dynamic-range quantization)
     using the same keras_to_tflite() procedure as train_and_export.py
  3. Saves to OUTPUT_DIR (server/models/ by default)
  4. Writes crossover_manifest.json next to the .tflite files
  5. Optionally uploads to the benchmark server

Usage:
    python generate_tcn_variants.py
    python generate_tcn_variants.py --server http://192.168.1.X:3000
    python generate_tcn_variants.py --widths 4 9 20 41 64   # custom sweep
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import requests
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

# ─── Constants (must match EnergyBenchmarkSession / Preprocessor) ─────────────

WINDOW_SIZE = 125   # timesteps
NUM_AXES    = 6     # AccX/Y/Z GyrX/Y/Z
NUM_CLASSES = 2     # fall / adl

# Default coarse-pass channel widths chosen to bracket the expected crossover.
# W=9  → ~111k MACs,  W=20 → ~495k MACs,  W=41 → ~1.98M MACs.
DEFAULT_WIDTHS = [9, 20, 41]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'server', 'models')


# ─── MAC formula ──────────────────────────────────────────────────────────────

def mac_count(width: int) -> int:
    """
    Analytic MAC count for the 4-layer dilated TCN with channel width W.

    Layer 1: 125 positions × k=3 × C_in=6  × W filters = 2250W
    Layer 2: 125 × 3 × W × W                              = 375W²
    Layer 3: 125 × 3 × W × W                              = 375W²
    Layer 4: 125 × 3 × W × W                              = 375W²
    Dense FC: W × 2                                         ≈ 2W (negligible)
    Total ≈ 1125W² + 2252W
    """
    return 1125 * width * width + 2252 * width


def width_for_target_macs(target: int) -> int:
    """
    Inverse of mac_count: largest integer W such that mac_count(W) <= target.
    Solves 1125W² + 2252W - target = 0 via quadratic formula.
    """
    disc = 2252 ** 2 + 4 * 1125 * target
    w = (-2252 + math.sqrt(disc)) / (2 * 1125)
    return max(1, int(w))


# ─── Model builder ────────────────────────────────────────────────────────────

def build_tcn_variant(width: int) -> tf.keras.Model:
    """
    Builds an untrained TCN with all Conv1D layers using [width] filters.
    Architecture is GPU-Delegate-compatible: only CONV_2D, PAD, GAP, and FC
    ops — no WHILE operator.
    """
    inputs = tf.keras.Input(shape=(WINDOW_SIZE, NUM_AXES), batch_size=1,
                            name=f'input_w{width}')
    x = tf.keras.layers.Conv1D(
        width, kernel_size=3, dilation_rate=1,
        padding='causal', activation='relu', name='conv1'
    )(inputs)
    x = tf.keras.layers.Conv1D(
        width, kernel_size=3, dilation_rate=2,
        padding='causal', activation='relu', name='conv2'
    )(x)
    x = tf.keras.layers.Conv1D(
        width, kernel_size=3, dilation_rate=4,
        padding='causal', activation='relu', name='conv3'
    )(x)
    x = tf.keras.layers.Conv1D(
        width, kernel_size=3, dilation_rate=8,
        padding='causal', activation='relu', name='conv4'
    )(x)
    x       = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax', name='fc')(x)
    return tf.keras.Model(inputs, outputs, name=f'tcn_w{width}')


# ─── TFLite export (identical to train_and_export.py) ────────────────────────

def keras_to_tflite_bytes(model: tf.keras.Model,
                          static_input_shape: list) -> bytes:
    """
    Freeze variables and convert to INT8 dynamic-range TFLite flatbuffer.
    Uses convert_variables_to_constants_v2 to eliminate READ_VARIABLE ops,
    which crash Mali-G68 GPU Delegate v2.
    """
    @tf.function(input_signature=[tf.TensorSpec(static_input_shape, tf.float32)])
    def _serve(x):
        return model(x, training=False)

    frozen_fn = convert_variables_to_constants_v2(_serve.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn], model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # INT8 dynamic-range
    return converter.convert()


# ─── Upload helper ────────────────────────────────────────────────────────────

def upload_model(server_url: str, model_name: str, tflite_path: str) -> bool:
    """Uploads a .tflite file to POST /benchmark/model on the server."""
    try:
        with open(tflite_path, 'rb') as f:
            r = requests.post(
                f'{server_url}/benchmark/model',
                files={'file': (f'{model_name}.tflite', f, 'application/octet-stream')},
                data={'modelName': model_name, 'preprocessMode': 'RAW_SEQUENCE'},
                timeout=30
            )
        r.raise_for_status()
        return True
    except Exception as exc:
        print(f'  Upload failed for {model_name}: {exc}')
        return False


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Generate scaled TCN variants for GPU/CPU crossover experiment'
    )
    parser.add_argument(
        '--widths', nargs='+', type=int, default=DEFAULT_WIDTHS,
        help='Channel widths to generate (default: 9 20 41)'
    )
    parser.add_argument(
        '--server', default='',
        help='Benchmark server URL (empty = skip upload)'
    )
    parser.add_argument(
        '--output-dir', default=OUTPUT_DIR,
        help='Output directory for .tflite files (default: server/models/)'
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    manifest = []

    print(f'Generating {len(args.widths)} TCN variants: widths={args.widths}')
    print(f'Output dir: {os.path.abspath(args.output_dir)}')
    print()

    for width in sorted(args.widths):
        macs      = mac_count(width)
        model_name = f'tcn_w{width}'
        out_path  = os.path.join(args.output_dir, f'{model_name}.tflite')

        print(f'[{model_name}]  width={width}  MACs={macs:,}')

        # Build model
        model = build_tcn_variant(width)
        params = model.count_params()
        print(f'  Parameters: {params:,}')

        # Export to TFLite INT8 (dynamic-range quantization, no calibration needed)
        tflite_bytes = keras_to_tflite_bytes(model, static_input_shape=[1, WINDOW_SIZE, NUM_AXES])
        kb = len(tflite_bytes) / 1024

        with open(out_path, 'wb') as f:
            f.write(tflite_bytes)
        print(f'  Saved: {out_path}  ({kb:.1f} KB)')

        # Quick sanity-check: load with Python interpreter
        interp = tf.lite.Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
        inp  = interp.get_input_details()[0]
        outp = interp.get_output_details()[0]
        assert list(inp['shape'])  == [1, WINDOW_SIZE, NUM_AXES], f'Unexpected input shape {inp["shape"]}'
        assert list(outp['shape']) == [1, NUM_CLASSES],           f'Unexpected output shape {outp["shape"]}'
        # One dummy inference to verify no crash
        dummy = np.zeros(inp['shape'], dtype=np.float32)
        interp.set_tensor(inp['index'], dummy)
        interp.invoke()
        print(f'  ✓ TFLite OK  input={list(inp["shape"])}  output={list(outp["shape"])}')

        manifest.append({
            'modelName'    : model_name,
            'channelWidth' : width,
            'macCount'     : macs,
            'params'       : params,
            'sizeKb'       : round(kb, 1),
            'preprocessMode': 'RAW_SEQUENCE'
        })

        # Upload to server
        if args.server:
            ok = upload_model(args.server, model_name, out_path)
            print(f'  {"✓ Uploaded" if ok else "✗ Upload failed"}')

        print()

    # Write crossover_manifest.json alongside the .tflite files
    manifest_path = os.path.join(args.output_dir, 'crossover_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'Manifest written: {manifest_path}')

    # Print summary table
    print()
    print(f'{"Model":<14} {"Width":>6} {"MACs":>12} {"Params":>8} {"Size KB":>8}')
    print('-' * 56)
    for entry in manifest:
        print(f'{entry["modelName"]:<14} {entry["channelWidth"]:>6} '
              f'{entry["macCount"]:>12,} {entry["params"]:>8,} {entry["sizeKb"]:>8.1f}')

    print()
    print('Next step: on the Galaxy Watch Ultra, tap "Crossover GPU/CPU" in the app.')
    print('The app will fetch this manifest and run the latency sweep automatically.')


if __name__ == '__main__':
    main()
