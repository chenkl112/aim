from pathlib import Path
import onnx
from onnx import helper
import argparse
parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
p=args.directory/'yolov8_ax650_static.onnx';m=onnx.load(p)
producer={out:n for n in m.graph.node for out in n.output};last=producer['output0/sink_port_0'];parts=last.input
channels=[4,2,8];outputs=[]
assert len(parts)==3,parts
for name,count in zip(parts,channels):outputs.append(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1,count,6300]))
while m.graph.output:m.graph.output.pop()
m.graph.output.extend(outputs);m.graph.node.remove(last);onnx.checker.check_model(m)
out=p.parent/'yolov8_ax650_split.onnx';onnx.save(m,out);print([(x.name,[d.dim_value for d in x.type.tensor_type.shape.dim]) for x in m.graph.output]);print('wrote',out)
