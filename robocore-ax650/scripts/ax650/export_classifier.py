#!/usr/bin/env python3
from pathlib import Path
import cv2,numpy as np,openvino as ov,onnx,json,tarfile
import argparse
parser=argparse.ArgumentParser(description='Compile inputs for the original tiny_resnet AX650 classifier.');parser.add_argument('output',type=Path);parser.add_argument('calibration_images',type=Path);args=parser.parse_args()
repo=Path(__file__).resolve().parents[2];root=args.calibration_images.resolve();dst=args.output.resolve();dst.mkdir(exist_ok=True);cal=dst/'calibration';cal.mkdir(exist_ok=True)
core=ov.Core();model=core.compile_model(core.read_model(repo/'assets/yolov8_640x480.xml'),'CPU',{'INFERENCE_NUM_THREADS':2});records=[]
for file in sorted(root.glob('*.jpg')):
 image=cv2.imread(str(file));data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB).transpose(2,0,1)[None].astype(np.float32)/255
 out=model(data)[0].reshape(14,6300);scores=out[4:6].max(axis=0);boxes=[];ids=np.flatnonzero(scores>=.7)
 for idx in ids:
  x,y,w,h=out[:4,idx];boxes.append([int(x-w/2),int(y-h/2),int(w),int(h)])
 keep=cv2.dnn.NMSBoxes(boxes,scores[ids].tolist(),.7,.3)
 for item in np.asarray(keep).reshape(-1):
  idx=ids[item];p=out[6:,idx].reshape(4,2)[[0,3,2,1]]
  tl=(p[0]+p[3])/2-(p[3]-p[0])*1.125;bl=(p[0]+p[3])/2+(p[3]-p[0])*1.125
  tr=(p[2]+p[1])/2-(p[2]-p[1])*1.125;br=(p[2]+p[1])/2+(p[2]-p[1])*1.125
  left=int(np.clip(min(tl[0],bl[0]),0,640));right=int(np.clip(max(tr[0],br[0]),0,640));top=int(np.clip(min(tl[1],tr[1]),0,480));bottom=int(np.clip(max(bl[1],br[1]),0,480))
  if right<=left or bottom<=top:continue
  gray=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY);scale=min(32/gray.shape[1],32/gray.shape[0]);h,w=int(gray.shape[0]*scale),int(gray.shape[1]*scale)
  if h<1 or w<1:continue
  image32=np.zeros((32,32),np.uint8);image32[:h,:w]=cv2.resize(gray,(w,h));name=f'{len(records):03}.png';cv2.imwrite(str(cal/name),image32);records.append({'file':name,'source':file.name,'candidate':int(idx)})
with tarfile.open(dst/'calibration.tar','w') as tar:
 for file in sorted(cal.glob('*.png')):tar.add(file,arcname=file.name)
(dst/'calibration-sources.json').write_text(json.dumps(records,indent=2))
m=onnx.load(repo/'assets/tiny_resnet.onnx')
for v in list(m.graph.input)+list(m.graph.output):v.type.tensor_type.shape.dim[0].dim_value=1
m=onnx.shape_inference.infer_shapes(m);onnx.checker.check_model(m);onnx.save(m,dst/'tiny_resnet_static.onnx')
cfg={'model_type':'ONNX','npu_mode':'NPU1','quant':{'input_configs':[{'tensor_name':'input','calibration_dataset':str(dst/'calibration.tar'),'calibration_size':len(records),'calibration_mean':[0],'calibration_std':[255]}],'calibration_method':'MSE','precision_analysis':False},'input_processors':[{'tensor_name':'input','tensor_format':'GRAY','src_format':'GRAY','src_dtype':'U8','src_layout':'NHWC','csc_mode':'NoCSC','mean':[0],'std':[255]}],'output_processors':[],'compiler':{'check':0},'onnx_opt':{'disable_onnx_optimization':True,'enable_onnxsim':False}}
(dst/'pulsar2.json').write_text(json.dumps(cfg,indent=2));print('real classifier crops',len(records))
