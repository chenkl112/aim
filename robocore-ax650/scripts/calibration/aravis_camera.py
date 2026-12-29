"""Aravis C API capture; explicit buffer ownership avoids GI wrapper lifetime issues."""
import ctypes as c
import cv2
import numpy as np
import time


class Error(c.Structure):
    _fields_ = [('domain',c.c_uint),('code',c.c_int),('message',c.c_char_p)]


def frames(intrinsics, stopped):
    arv = c.CDLL('libaravis-0.8.so.0')
    obj = c.CDLL('libgobject-2.0.so.0')
    glib = c.CDLL('libglib-2.0.so.0')
    obj.g_object_unref.argtypes = [c.c_void_p]
    glib.g_error_free.argtypes = [c.c_void_p]
    def bind(name, result, types):
        fn = getattr(arv,name)
        fn.restype = result
        fn.argtypes = types
        return fn
    def checked(name, result, types, *args):
        error = c.c_void_p()
        value = bind(name,result,types+[c.POINTER(c.c_void_p)])(*args,c.byref(error))
        if error:
            message = c.cast(error,c.POINTER(Error)).contents.message.decode(errors='replace')
            glib.g_error_free(error)
            raise RuntimeError(name+': '+message)
        return value
    pointer = c.c_void_p
    camera = checked('arv_camera_new',pointer,[c.c_char_p],intrinsics['camera_id'].encode())
    if not camera:
        raise RuntimeError('Calibrated CS016 camera not found')
    stream = None
    try:
        width,height = intrinsics['image_width'],intrinsics['image_height']
        checked('arv_camera_set_region',None,[pointer,c.c_int,c.c_int,c.c_int,c.c_int],camera,0,0,width,height)
        # ArvAcquisitionMode continuous=0; enums here belong to Aravis, not GenICam register values.
        checked('arv_camera_set_acquisition_mode',None,[pointer,c.c_int],camera,0)
        checked('arv_camera_clear_triggers',None,[pointer],camera)
        checked('arv_camera_set_exposure_time_auto',None,[pointer,c.c_int],camera,0)
        checked('arv_camera_set_exposure_time',None,[pointer,c.c_double],camera,float(intrinsics['exposure_us']))
        checked('arv_camera_set_gain_auto',None,[pointer,c.c_int],camera,2)
        checked('arv_camera_set_frame_rate',None,[pointer,c.c_double],camera,15.)
        pixel = checked('arv_camera_get_pixel_format_as_string',c.c_char_p,[pointer],camera).decode()
        if pixel not in ('BayerRG8','Mono8'):
            raise RuntimeError('Unsupported pixel format '+pixel)
        payload = checked('arv_camera_get_payload',c.c_uint,[pointer],camera)
        stream = checked('arv_camera_create_stream',pointer,[pointer,pointer,pointer],camera,None,None)
        if not stream or payload < width*height:
            raise RuntimeError('Invalid camera stream or payload')
        allocate = bind('arv_buffer_new_allocate',pointer,[c.c_size_t])
        push = bind('arv_stream_push_buffer',None,[pointer,pointer])
        pop = bind('arv_stream_timeout_pop_buffer',pointer,[pointer,c.c_uint64])
        status = bind('arv_buffer_get_status',c.c_int,[pointer])
        data_of = bind('arv_buffer_get_data',pointer,[pointer,c.POINTER(c.c_size_t)])
        image_width = bind('arv_buffer_get_image_width',c.c_int,[pointer])
        image_height = bind('arv_buffer_get_image_height',c.c_int,[pointer])
        for _ in range(12):
            buffer = allocate(payload)
            if not buffer:
                raise RuntimeError('Cannot allocate camera buffer')
            push(stream,buffer)
        checked('arv_camera_start_acquisition',None,[pointer],camera)
        last = time.monotonic()
        control_read = last
        while not stopped.is_set():
            if time.monotonic()-control_read >= .5:
                checked('arv_camera_get_exposure_time',c.c_double,[pointer],camera)
                control_read = time.monotonic()
            buffer = pop(stream,200000)
            if not buffer:
                if time.monotonic()-last > 3:
                    raise RuntimeError('Camera stream timeout')
                continue
            try:
                if status(buffer) != 0:
                    if time.monotonic()-last > 3:
                        raise RuntimeError('Camera keeps returning incomplete frames')
                    continue
                size = c.c_size_t()
                data = data_of(buffer,c.byref(size))
                if (image_width(buffer),image_height(buffer)) != (width,height) or size.value != width*height:
                    raise RuntimeError('Camera resolution/stride differs from calibrated raw format')
                raw = np.ctypeslib.as_array(c.cast(data,c.POINTER(c.c_uint8)),shape=(width*height,)).reshape(height,width)
                frame = cv2.cvtColor(raw,cv2.COLOR_BayerBG2BGR if pixel == 'BayerRG8' else cv2.COLOR_GRAY2BGR)
                last = time.monotonic()
            finally:
                push(stream,buffer)
            yield last,frame
    finally:
        try:
            checked('arv_camera_stop_acquisition',None,[pointer],camera)
        finally:
            if stream:
                obj.g_object_unref(stream)
            obj.g_object_unref(camera)
