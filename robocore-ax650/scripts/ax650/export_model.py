#!/usr/bin/env python3
"""Export the checked-in IR and prepare the AX650 split-output PTQ graph."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import helper

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('calibration_tar', type=Path)
parser.add_argument('--isolate-scores', action='store_true', help='Use separate score-logit quantization')
parser.add_argument('--calibration-size', type=int, default=64)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, '-m', 'openvino2onnx', '--opset-version', '17',
                str(root / 'assets/yolov8_640x480.xml'),
                str(out / 'yolov8_640x480.onnx')], check=True)
model = onnx.load(out / 'yolov8_640x480.onnx')
for node in model.graph.node:
    if node.op_type in ('QuantizeLinear', 'DequantizeLinear'):
        if not any(attr.name == 'axis' for attr in node.attribute):
            node.attribute.append(helper.make_attribute('axis', 1))
onnx.checker.check_model(model)
onnx.save(model, out / 'yolov8_ax650.onnx')
for script in ('export_float_weights.py', 'normalize_onnx.py', 'split_yolov8_outputs.py'):
    subprocess.run([sys.executable, str(Path(__file__).parent / 'model' / script), str(out)],
                   check=True)
config = json.loads((Path(__file__).parent / 'model/pulsar2.json').read_text())
config['quant']['input_configs'][0]['calibration_dataset'] = str(args.calibration_tar.resolve())
if args.calibration_size < 1:
    parser.error('--calibration-size must be positive')
config['quant']['input_configs'][0]['calibration_size'] = args.calibration_size
if args.isolate_scores:
    subprocess.run([sys.executable, str(Path(__file__).parent / 'model/isolate_scores.py'), str(out)], check=True)
    names = ['/model.28/Sigmoid', 'ax650_score_concat'] + [f'ax650_score_reshape_{i}' for i in range(3)]
    config['quant']['layer_configs'].extend(
        {'layer_name': name, 'data_type': 'S16', 'output_data_type': 'S16'} for name in names)
(out / 'pulsar2.json').write_text(json.dumps(config, indent=2) + '\n')
print('Prepared graph and pulsar2.json in', out)
