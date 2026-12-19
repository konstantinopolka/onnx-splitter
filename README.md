# ONNX Split

Utility for extracting neural network and postprocessing subgraphs from YOLO26 ONNX models for deployment on Hailo-8.

The neural network runs on the NPU using a compiled HEF model, while postprocessing is performed on the host CPU using ONNX Runtime.

## Project Structure

```text
onnx-split/
├── configs/     # Reusable configuration templates
├── models/      # Model-specific configurations and ONNX artifacts
├── scripts/     # Extraction and validation scripts
└── .venv/       # Python virtual environment
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Prepare the model and configuration

Create a model directory and add the exported ONNX model.

```bash
mkdir -p models/yolo26s-stock

sed 's/yolo26n\//yolo26s\//g' configs/config_onnx_yolo26n.json \
    > models/yolo26s-stock/config.json
```

Adapt the configuration, including file paths, tensor mappings and class dimensions.

### 2. Verify tensor mappings

Inspect the HEF outputs and compare them with the configuration:

```bash
hailortcli parse-hef "{$HEF_PATH}"
```

Validate the corresponding ONNX tensor names and shapes:

```bash
python scripts/validate_tensor_mapping.py \
    --config models/yolo26s-stock/config.json
```

### 3. Extract the subgraphs

```bash
python scripts/extract_postprocessing.py \
    --config models/yolo26s-stock/config.json
```

## Model Artifacts

Each model directory contains:

- `config.json`: Tensor mapping and extraction configuration.
- `<model>.onnx`: Original complete ONNX model.
- `<model>_neural.onnx`: Neural network subgraph.
- `<model>_postprocessing.onnx`: Postprocessing subgraph.

ONNX files are excluded from version control.

## Acknowledgements

The extraction script and initial configuration template originate from the [Hailo Apps](https://github.com/hailo-ai/hailo-apps) repository.
