"""Keep trained/dequantized weights, remove activation fake quantization for AX PTQ."""
from pathlib import Path
import onnx,numpy as np
from onnx import numpy_helper,helper
import argparse
parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
root=args.directory;m=onnx.load(root/'yolov8_ax650.onnx');g=m.graph
constants={t.name:numpy_helper.to_array(t) for t in g.initializer}
for n in g.node:
 if n.op_type=='Constant':
  value=next((a.t for a in n.attribute if a.name=='value'),None)
  if value is not None:constants[n.output[0]]=numpy_helper.to_array(value)
producer={o:n for n in g.node for o in n.output};replace={};drop=set();activation_pairs=0;weights=0
for n in g.node:
 if n.op_type!='DequantizeLinear':continue
 q=producer.get(n.input[0])
 if q is not None and q.op_type=='QuantizeLinear' and list(q.input[1:])==list(n.input[1:]):
  replace[n.output[0]]=q.input[0];drop.add(n.name);drop.add(q.name);activation_pairs+=1
 elif all(x in constants for x in n.input):
  value=constants[n.input[0]];scale=constants[n.input[1]];zero=constants[n.input[2]] if len(n.input)>2 else np.asarray(0)
  axis=next((a.i for a in n.attribute if a.name=='axis'),1)
  if scale.ndim>0 and scale.size>1:
   shape=[1]*value.ndim;shape[axis]=scale.size;scale=scale.reshape(shape);zero=zero.reshape(shape)
  result=(value.astype(np.float32)-zero.astype(np.float32))*scale.astype(np.float32)
  g.initializer.append(numpy_helper.from_array(result.astype(np.float32),n.output[0]));drop.add(n.name);weights+=1
 else:raise RuntimeError('Unhandled quantization node '+n.name)
def source(name):
 while name in replace:name=replace[name]
 return name
retained=[]
for n in g.node:
 if n.name in drop:continue
 for i,name in enumerate(n.input):n.input[i]=source(name)
 retained.append(n)
del g.node[:];g.node.extend(retained)
for output in g.output:output.name=source(output.name)
onnx.checker.check_model(m);onnx.save(m,root/'yolov8_float_for_ax650.onnx')
print({'activation_fake_quant_pairs_removed':activation_pairs,'dequantized_trained_weights':weights})
