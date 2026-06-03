import cv2
import numpy as np
import mvsdk
import platform
import time

def calibrate_white_balance(hCamera, frames=10):

    print("White balance calibration...")

    for i in range(frames):

        try:
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera,200)
            mvsdk.CameraReleaseImageBuffer(hCamera,pRawData)

            mvsdk.CameraSetOnceWB(hCamera)

        except:
            pass

        time.sleep(0.05)

    mvsdk.CameraSetWbMode(hCamera,0)

    print("White balance locked")

DevList = mvsdk.CameraEnumerateDevice()

if len(DevList) < 1:
    raise Exception("Camera not found")

DevInfo = DevList[0]

hCamera = mvsdk.CameraInit(DevInfo,-1,-1)

cap = mvsdk.CameraGetCapability(hCamera)

modeMono = (cap.sIspCapacity.bMonoSensor != 0)

if modeMono:
    mvsdk.CameraSetIspOutFormat(hCamera,mvsdk.CAMERA_MEDIA_TYPE_MONO8)
else:
    mvsdk.CameraSetIspOutFormat(hCamera,mvsdk.CAMERA_MEDIA_TYPE_BGR8)

mvsdk.CameraSetAeState(hCamera,0)
mvsdk.CameraSetExposureTime(hCamera,3500)
mvsdk.CameraSetAnalogGain(hCamera,32)
mvsdk.CameraSetTriggerMode(hCamera,0)
mvsdk.CameraSetFrameSpeed(hCamera,3)
mvsdk.CameraSetWbMode(hCamera,1)
W,H = 1280,1024

resize = mvsdk.tSdkImageResolution(
    iIndex=0xFF,
    iHOffsetFOV=0,
    iVOffsetFOV=0,
    iWidthFOV=W,
    iHeightFOV=H,
    iWidth=W,
    iHeight=H
)

mvsdk.CameraSetImageResolution(hCamera,resize)

mvsdk.CameraPlay(hCamera)

calibrate_white_balance(hCamera,10)

mvsdk.CameraSetFrameSpeed(hCamera,3)

FrameBufferSize = W*H*(1 if modeMono else 3)
pFrameBuffer = mvsdk.CameraAlignMalloc(FrameBufferSize,16)

print("Press 's' to save image")
print("Press ESC to quit")

try:

    while True:

        try:

            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera,200)

            mvsdk.CameraImageProcess(hCamera,pRawData,pFrameBuffer,FrameHead)

            mvsdk.CameraReleaseImageBuffer(hCamera,pRawData)

            if platform.system()=="Windows":
                mvsdk.CameraFlipFrameBuffer(pFrameBuffer,FrameHead,1)

            frame_data=(mvsdk.c_ubyte*FrameHead.uBytes).from_address(pFrameBuffer)

            img=np.frombuffer(frame_data,dtype=np.uint8)

            img=img.reshape((FrameHead.iHeight,
                             FrameHead.iWidth,
                             1 if modeMono else 3))

            if modeMono:
                img=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)

            preview = cv2.resize(img,(640,512))

            cv2.imshow("Huateng Camera Capture",preview)

            key=cv2.waitKey(1)&0xFF

            # save image
            if key==ord('s'):

                filename=f"capture_{int(time.time())}.png"

                cv2.imwrite(filename,img)

                print("Image saved:",filename)

            elif key==27:
                break

        except mvsdk.CameraException as e:

            if e.error_code != mvsdk.CAMERA_STATUS_TIME_OUT:

                print("Camera error:",e.message)

finally:

    mvsdk.CameraUnInit(hCamera)
    mvsdk.CameraAlignFree(pFrameBuffer)
    cv2.destroyAllWindows()

    print("Camera closed")