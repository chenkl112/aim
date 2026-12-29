#!/usr/bin/env python3
"""Keep score logits out of the box-distribution concat before AX650 quantization."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
args = parser.parse_args()
model = onnx.load(args.directory / 'yolov8_ax650_split.onnx')
producers = {out: node for node in model.graph.node for out in node.output}
nodes, parts = [], []
for index, count in enumerate((4800, 1200, 300)):
    source = f'/model.28/cv3.{index}/cv3.{index}.2/Conv_output2'
    if source not in producers:
        raise ValueError('Missing original score branch: ' + source)
    shape = f'ax650_score_shape_{index}'
    model.graph.initializer.append(numpy_helper.from_array(np.array([1, 2, count], np.int64), shape))
    output = f'ax650_scores_{index}'
    nodes.append(helper.make_node('Reshape', [source, shape], [output], name=f'ax650_score_reshape_{index}'))
    parts.append(output)
nodes.append(helper.make_node('Concat', parts, ['ax650_score_logits'], name='ax650_score_concat', axis=2))
result, changed = [], False
for node in model.graph.node:
    if node.name == '/model.28/Sigmoid':
        result.extend(nodes)
        node.input[0] = 'ax650_score_logits'
        changed = True
    result.append(node)
if not changed:
    raise ValueError('Missing original score sigmoid')
del model.graph.node[:]
model.graph.node.extend(result)
onnx.checker.check_model(model)
onnx.save(model, args.directory / 'yolov8_isolated_scores.onnx')
