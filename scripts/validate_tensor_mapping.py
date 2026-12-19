import argparse
import json
from pathlib import Path

import onnx

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
args = parser.parse_args()

config = json.loads(args.config.read_text())
model_path = args.config.parent / config["full_onnx_path"]
model = onnx.shape_inference.infer_shapes(onnx.load(model_path))

tensors = {
    v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
    for v in model.graph.value_info
}

failed = False

for hef, (name, expected) in config["output_tensor_mapping"].items():
    actual = tensors.get(name)
    ok = actual == [1, *expected]
    failed |= not ok

    print(f"{'OK' if ok else 'FAIL'}: {hef}")
    print(f"  Expected: {[1, *expected]}")
    print(f"  Actual:   {actual}")

raise SystemExit(1 if failed else 0)
