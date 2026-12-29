"""Supervise MVS acquisition so a USB transport timeout cannot freeze calibration."""
import multiprocessing
from multiprocessing import shared_memory
import queue
import time
import numpy as np


def worker(intrinsics, memory_name, output, stop_event):
    memory = shared_memory.SharedMemory(name=memory_name)
    try:
        from mvs_camera_capture import frames
        settings={}
        sequence=0
        for stamp,image in frames(intrinsics,stop_event,settings):
            slot=sequence%2
            size=image.nbytes
            memory.buf[slot*size:(slot+1)*size]=image.tobytes()
            sequence+=1
            try:
                while True:output.get_nowait()
            except queue.Empty:pass
            output.put_nowait(('frame',slot,stamp,sequence,settings.copy()))
    except BaseException as error:
        try:output.put(('error',str(error)))
        except Exception:pass
    finally:
        memory.close()


class Camera:
    def __init__(self, intrinsics, publish, error, report_settings):
        self.intrinsics=intrinsics
        self.publish=publish
        self.report_error=error
        self.report_settings=report_settings
        self.stopped=False
        self.context=multiprocessing.get_context('spawn')
        self.stop_event=self.context.Event()
        self.queue=self.context.Queue(maxsize=3)
        width,height=intrinsics['image_width'],intrinsics['image_height']
        self.shape=(height,width,3)
        self.frame_bytes=height*width*3
        self.memory=shared_memory.SharedMemory(create=True,size=self.frame_bytes*2)
        self.process=None
        self.start_worker()

    def start_worker(self):
        self.process=self.context.Process(target=worker,args=(self.intrinsics,self.memory.name,
                                                               self.queue,self.stop_event),daemon=True)
        self.process.start()

    def stop_worker(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate();self.process.join(1)
                if self.process.is_alive():
                    self.process.kill();self.process.join(1)
            self.process.close();self.process=None

    def run(self):
        last_frame=time.monotonic()
        retry_at=0
        received_frame=False
        try:
            while not self.stopped:
                if self.process is None:
                    if time.monotonic()<retry_at:
                        time.sleep(.05);continue
                    self.stop_event.clear()
                    self.start_worker()
                    last_frame=time.monotonic()
                    received_frame=False
                try:
                    item=self.queue.get(timeout=.2)
                except queue.Empty:
                    if not self.process.is_alive():
                        self.report_error('MVS acquisition exited; restarting camera')
                        self.stop_worker();retry_at=time.monotonic()+.5
                    elif time.monotonic()-last_frame>(1.5 if received_frame else 8):
                        self.report_error('MVS frame timeout; restarting camera')
                        self.stop_worker();retry_at=time.monotonic()+.5
                    continue
                if item[0]=='error':
                    self.report_error(item[1])
                    self.stop_worker();retry_at=time.monotonic()+.5
                elif item[0]=='frame':
                    _,slot,stamp,count,settings=item
                    if settings.get('exposure_us') is not None:self.report_settings(settings)
                    start=slot*self.frame_bytes
                    image=np.ndarray(self.shape,dtype=np.uint8,buffer=self.memory.buf,offset=start).copy()
                    last_frame=time.monotonic()
                    received_frame=True
                    self.report_error('')
                    self.publish(stamp,image,count)
        finally:
            self.stop_worker()
            self.queue.close()
            self.memory.close();self.memory.unlink()

    def stop(self):
        self.stopped=True
        self.stop_event.set()
