# ONNX Split

Utility for extracting neural network and postprocessing subgraphs from YOLO26 ONNX models for deployment on Hailo-8.

The neural network runs on the NPU using a compiled HEF model, while postprocessing is performed on the host CPU using ONNX Runtime.

## Project Structure

```text
onnx-split/
├── configs/     # Reusable configuration templates
├── models/      # Model-specific configurations and ONNX artifacts
├── scripts/     # ONNX extraction scripts
└── .venv/       # Python virtual environment
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. Create a model-specific directory under `models/`.
2. Add the exported ONNX model and adapt the JSON configuration.
3. Verify the HEF output names and corresponding ONNX tensor names and shapes.
4. Run the extraction:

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

## Acknowledgements

The extraction script and initial configuration template originate from the [Hailo Apps](https://github.com/hailo-ai/hailo-apps) repository.
