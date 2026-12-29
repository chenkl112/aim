from pathlib import Path
import onnx,numpy as np
from onnx import numpy_helper,helper
import argparse
parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
root=args.directory;m=onnx.load(root/'yolov8_float_for_ax650.onnx');g=m.graph;constants={x.name:numpy_helper.to_array(x) for x in g.initializer};retained=[]
for node in g.node:
 if node.op_type=='Constant':
  t=next(a.t for a in node.attribute if a.name=='value');v=numpy_helper.to_array(t);constants[node.output[0]]=v;g.initializer.append(numpy_helper.from_array(v,node.output[0]))
 else:retained.append(node)
del g.node[:];g.node.extend(retained);count=0
for node in g.node:
 if node.op_type!='Slice':continue
 starts=constants[node.input[1]];length=starts.size
 while len(node.input)<5:node.input.append('')
 for index,value,suffix in [(3,np.arange(length,dtype=np.int64),'axes'),(4,np.ones(length,dtype=np.int64),'steps')]:
  if not node.input[index]:
   name=node.name+'/explicit_'+suffix;node.input[index]=name;g.initializer.append(numpy_helper.from_array(value,name));count+=1
onnx.checker.check_model(m);onnx.save(m,root/'yolov8_ax650_static.onnx');print('Explicit optional Slice inputs:',count)
