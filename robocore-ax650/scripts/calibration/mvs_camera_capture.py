"""Single-owner Hikrobot MV-CS016 capture via the installed MVS SDK."""
import ctypes as c
import os
import sys
import time
import cv2
import numpy as np


def frames(intrinsics, stopped, settings):
    sys.path.insert(0,'/opt/MVS/Samples/aarch64/Python/MvImport')
    os.environ.setdefault('MVCAM_COMMON_RUNENV','/opt/MVS/lib')
    import MvCameraControl_class as sdk
    def check(code,operation):
        if code:raise RuntimeError('%s failed: 0x%08x'%(operation,code))
    devices=sdk.MV_CC_DEVICE_INFO_LIST()
    check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_USB_DEVICE,devices),'Enumerate USB cameras')
    serial=intrinsics['camera_id'].rsplit('-',1)[-1]
    selected=None
    for i in range(devices.nDeviceNum):
        device=c.cast(devices.pDeviceInfo[i],c.POINTER(sdk.MV_CC_DEVICE_INFO)).contents
        identity=bytes(device.SpecialInfo.stUsb3VInfo.chSerialNumber).split(b'\0')[0].decode()
        if identity==serial:selected=device;break
    if selected is None:raise RuntimeError('Calibrated CS016 camera '+serial+' not found')
    camera=sdk.MvCamera();check(camera.MV_CC_CreateHandle(selected),'Create camera handle')
    opened=grabbing=False
    try:
        check(camera.MV_CC_OpenDevice(sdk.MV_ACCESS_Exclusive,0),'Open camera');opened=True
        for name,value in [('TriggerMode',0),('AcquisitionMode',2),('ExposureAuto',0),('GainAuto',2)]:
            check(camera.MV_CC_SetEnumValue(name,value),name)
        for name,value in [('OffsetX',0),('OffsetY',0),('Width',intrinsics['image_width']),('Height',intrinsics['image_height'])]:
            check(camera.MV_CC_SetIntValue(name,value),name)
        exposure_us=float(os.environ.get('MVS_EXPOSURE_US',intrinsics['exposure_us']))
        check(camera.MV_CC_SetFloatValue('ExposureTime',exposure_us),'ExposureTime')
        check(camera.MV_CC_SetBoolValue('AcquisitionFrameRateEnable',True),'Enable frame rate')
        check(camera.MV_CC_SetFloatValue('AcquisitionFrameRate',15.),'Frame rate')
        exposure=sdk.MVCC_FLOATVALUE();check(camera.MV_CC_GetFloatValue('ExposureTime',exposure),'Read exposure')
        gain=sdk.MVCC_FLOATVALUE();check(camera.MV_CC_GetFloatValue('Gain',gain),'Read gain')
        settings.update(exposure_us=float(exposure.fCurValue),gain_db=float(gain.fCurValue),
                        gain_range_db=[float(gain.fMin),float(gain.fMax)])
        if abs(exposure.fCurValue-exposure_us)>1:
            raise RuntimeError('Exposure readback differs from requested exposure')
        payload=sdk.MVCC_INTVALUE();check(camera.MV_CC_GetIntValue('PayloadSize',payload),'PayloadSize')
        width,height=intrinsics['image_width'],intrinsics['image_height']
        if payload.nCurValue<width*height:raise RuntimeError('Invalid camera payload')
        data=(c.c_ubyte*payload.nCurValue)();info=sdk.MV_FRAME_OUT_INFO_EX()
        check(camera.MV_CC_StartGrabbing(),'Start acquisition');grabbing=True
        last=time.monotonic()
        while not stopped.is_set():
            code=camera.MV_CC_GetOneFrameTimeout(data,len(data),info,300)
            if code:
                if time.monotonic()-last>3:raise RuntimeError('MVS camera timeout: 0x%08x'%code)
                continue
            if (info.nWidth,info.nHeight)!=(width,height):raise RuntimeError('Resolution differs from intrinsics')
            if info.enPixelType not in (sdk.PixelType_Gvsp_BayerRG8,sdk.PixelType_Gvsp_Mono8):
                raise RuntimeError('Unsupported pixel format 0x%x'%info.enPixelType)
            raw=np.ctypeslib.as_array(data)[:width*height].reshape(height,width)
            image=cv2.cvtColor(raw,cv2.COLOR_BayerBG2BGR if info.enPixelType==sdk.PixelType_Gvsp_BayerRG8 else cv2.COLOR_GRAY2BGR)
            last=time.monotonic()
            yield last,image
    finally:
        if grabbing:camera.MV_CC_StopGrabbing()
        if opened:camera.MV_CC_CloseDevice()
        camera.MV_CC_DestroyHandle()
