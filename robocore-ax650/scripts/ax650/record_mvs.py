"""录制专用 MVS 采集：沿用实时相机的去马赛克方法，附加原始帧号和时间戳。"""
import ctypes as c
import os
import sys
import time
import cv2
import numpy as np


def frames(intrinsics, stopped, settings, fps=15., raw=False):
    sys.path.insert(0,'/opt/MVS/Samples/aarch64/Python/MvImport')
    os.environ.setdefault('MVCAM_COMMON_RUNENV','/opt/MVS/lib')
    import MvCameraControl_class as sdk
    def check(code,operation):
        if code:raise RuntimeError('%s failed: 0x%08x'%(operation,code))
    devices=sdk.MV_CC_DEVICE_INFO_LIST()
    check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_USB_DEVICE,devices),'Enumerate USB cameras')
    serial=intrinsics['camera_id']
    selected=None
    for i in range(devices.nDeviceNum):
        device=c.cast(devices.pDeviceInfo[i],c.POINTER(sdk.MV_CC_DEVICE_INFO)).contents
        identity=bytes(device.SpecialInfo.stUsb3VInfo.chSerialNumber).split(b'\0')[0].decode()
        if identity==serial:selected=device;break
    if selected is None:raise RuntimeError('MVS camera '+serial+' not found')
    camera=sdk.MvCamera();check(camera.MV_CC_CreateHandle(selected),'Create camera handle')
    opened=grabbing=False
    try:
        check(camera.MV_CC_OpenDevice(sdk.MV_ACCESS_Exclusive,0),'Open camera');opened=True
        requested_gain=intrinsics.get('gain_db')
        for name,value in [('TriggerMode',0),('AcquisitionMode',2),('ExposureAuto',0),
                           ('GainAuto',0 if requested_gain is not None else 2)]:
            check(camera.MV_CC_SetEnumValue(name,value),name)
        if requested_gain is not None:
            gain_range=sdk.MVCC_FLOATVALUE()
            check(camera.MV_CC_GetFloatValue('Gain',gain_range),'Read gain range')
            if not gain_range.fMin <= requested_gain <= gain_range.fMax:
                raise ValueError('camera.gain_db is outside device Gain range')
            check(camera.MV_CC_SetFloatValue('Gain',float(requested_gain)),'Gain')
        for name,value in [('OffsetX',0),('OffsetY',0),('Width',intrinsics['image_width']),('Height',intrinsics['image_height'])]:
            check(camera.MV_CC_SetIntValue(name,value),name)
        exposure_us=float(os.environ.get('MVS_EXPOSURE_US',intrinsics['exposure_us']))
        check(camera.MV_CC_SetFloatValue('ExposureTime',exposure_us),'ExposureTime')
        check(camera.MV_CC_SetBoolValue('AcquisitionFrameRateEnable',fps>0),'Frame rate enable')
        if fps>0:
            check(camera.MV_CC_SetFloatValue('AcquisitionFrameRate',float(fps)),'Frame rate')
        rate=sdk.MVCC_FLOATVALUE()
        check(camera.MV_CC_GetFloatValue('AcquisitionFrameRate',rate),'Read frame rate')
        exposure=sdk.MVCC_FLOATVALUE();check(camera.MV_CC_GetFloatValue('ExposureTime',exposure),'Read exposure')
        gain=sdk.MVCC_FLOATVALUE();check(camera.MV_CC_GetFloatValue('Gain',gain),'Read gain')
        gain_auto=sdk.MVCC_ENUMVALUE();check(camera.MV_CC_GetEnumValue('GainAuto',gain_auto),'Read GainAuto')
        settings.update(exposure_us=float(exposure.fCurValue),gain_db=float(gain.fCurValue),
                        gain_auto={0:'off',1:'once',2:'continuous'}.get(gain_auto.nCurValue,str(gain_auto.nCurValue)),
                        requested_gain_db=requested_gain, requested_camera_fps=float(fps),
                        acquisition_frame_rate_enabled=fps>0,
                        acquisition_frame_rate_readback=float(rate.fCurValue),
                        gain_range_db=[float(gain.fMin),float(gain.fMax)])
        if abs(exposure.fCurValue-exposure_us)>1:
            raise RuntimeError('Exposure readback differs from requested exposure')
        if requested_gain is not None and (gain_auto.nCurValue != 0 or abs(gain.fCurValue-requested_gain)>0.05):
            raise RuntimeError('Gain readback differs from requested manual gain')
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
            if info.nFrameLen<width*height:raise RuntimeError('Incomplete MVS frame')
            if info.enPixelType not in (sdk.PixelType_Gvsp_BayerRG8,sdk.PixelType_Gvsp_Mono8):
                raise RuntimeError('Unsupported pixel format 0x%x'%info.enPixelType)
            raw_frame=np.ctypeslib.as_array(data)[:width*height].reshape(height,width)
            stamp=time.monotonic()
            settings.update(frame_number=int(info.nFrameNum), pixel_type=int(info.enPixelType),
                            device_timestamp_ticks=(int(info.nDevTimeStampHigh)<<32)|int(info.nDevTimeStampLow))
            if raw:
                image=raw_frame
            else:
                image=cv2.cvtColor(raw_frame,cv2.COLOR_BayerBG2BGR if info.enPixelType==sdk.PixelType_Gvsp_BayerRG8 else cv2.COLOR_GRAY2BGR)
            last=time.monotonic()
            settings['host_capture_monotonic']=stamp
            yield last,image
    finally:
        if grabbing:camera.MV_CC_StopGrabbing()
        if opened:camera.MV_CC_CloseDevice()
        camera.MV_CC_DestroyHandle()
