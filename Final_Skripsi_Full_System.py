import cv2
import numpy as np
import mvsdk
import time
import platform
import threading
from pymodbus.client.serial import ModbusSerialClient
from collections import deque

PORT = "COM3"
SLAVE_ID = 1
relay_client = ModbusSerialClient(
    port=PORT,
    baudrate=9600,
    stopbits=1,
    bytesize=8,
    parity='N',
    timeout=1
)

relay_client.connect()

relay_lock = threading.Lock()

def relay_write(ch, state):
    with relay_lock:
        relay_client.write_coil(
            address=ch - 1,
            value=state,
            unit=SLAVE_ID
        )

def relay_on(ch):
    relay_write(ch, True)
    print(f"Relay {ch} ON")

def relay_off(ch):
    relay_write(ch, False)
    print(f"Relay {ch} OFF")

def trigger_relay(channel, off_time):
    def task():
        relay_off(channel)
        time.sleep(off_time)
        relay_on(channel)
    threading.Thread(target=task, daemon=True).start()

relay_on(1)
relay_on(2)

queue = deque()

EJECT_DELAY = 0.3

def calibrate_white_balance(hCamera, frames=10):
    print("White balance calibration...")
    for i in range(frames):
        try:
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera, 200)
            mvsdk.CameraReleaseImageBuffer(hCamera, pRawData)
            mvsdk.CameraSetOnceWB(hCamera)
        except:
            pass
        time.sleep(0.05)
    mvsdk.CameraSetWbMode(hCamera, 0)
    print("White balance locked")

DevList = mvsdk.CameraEnumerateDevice()
if len(DevList) < 1:
    raise Exception("Camera not found")

DevInfo = DevList[0]
hCamera = mvsdk.CameraInit(DevInfo, -1, -1)
cap = mvsdk.CameraGetCapability(hCamera)
modeMono = (cap.sIspCapacity.bMonoSensor != 0)

if modeMono:
    mvsdk.CameraSetIspOutFormat(hCamera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
else:
    mvsdk.CameraSetIspOutFormat(hCamera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

mvsdk.CameraSetAeState(hCamera, 0)
mvsdk.CameraSetExposureTime(hCamera, 3500)
mvsdk.CameraSetAnalogGain(hCamera, 32)
mvsdk.CameraSetTriggerMode(hCamera, 0)
mvsdk.CameraSetFrameSpeed(hCamera, 3)
mvsdk.CameraSetWbMode(hCamera, 1)

W, H = 1280, 1024
resize = mvsdk.tSdkImageResolution(
    iIndex=0xFF,
    iHOffsetFOV=0,
    iVOffsetFOV=0,
    iWidthFOV=W,
    iHeightFOV=H,
    iWidth=W,
    iHeight=H
)
mvsdk.CameraSetImageResolution(hCamera, resize)
mvsdk.CameraPlay(hCamera)

calibrate_white_balance(hCamera, 10)
mvsdk.CameraSetFrameSpeed(hCamera, 3)

FrameBufferSize = W * H * (1 if modeMono else 3)
pFrameBuffer = mvsdk.CameraAlignMalloc(FrameBufferSize, 16)

UNRIPE_HSV_LOWER = np.array([35, 150, 40])
UNRIPE_HSV_UPPER = np.array([75, 255, 255])
RIPE_HSV_LOWER = np.array([5, 150, 40])
RIPE_HSV_UPPER = np.array([25, 255, 255])

COUNT_LINE = 300
ROI_LEFT = (150, 0, 450, H)
ROI_RIGHT = (650, 0, 450, H)

left_unripe = 0
left_ripe = 0
right_unripe = 0
right_ripe = 0

tracked_objects = []
object_id = 0
MAX_DISTANCE = 150
TIMEOUT_FRAMES = 15

# ─────────────────────────────────────────────
#  FLOPs Tracker
# ─────────────────────────────────────────────
class FlopsTracker:
    """
    Menghitung estimasi FLOPs per frame secara real-time.

    Cakupan perhitungan (hanya 4 operasi dalam ROI):
      1. BGR->HSV     : ~36 ops/pixel  (normalisasi, pembagian, percabangan kanal)
      2. inRange      : ~6  ops/pixel  (3 kanal x 2 perbandingan, per mask)
      3. findContours : ~5  ops/pixel  (border-following, per mask)
      4. Tracking     : ~5  ops per pasangan deteksi x objek (sqrt jarak Euclidean)

    Basis area: ROI kiri + ROI kanan (450x1024 x 2 = 921.600 pixel)
    Operasi di luar ROI (resolusi kamera, flip buffer, dll) TIDAK dihitung.
    """

    # Konstanta ops/pixel
    OPS_BGR2HSV  = 36   # per pixel ROI
    OPS_INRANGE  = 6    # per pixel ROI, per mask
    OPS_CONTOURS = 5    # per pixel ROI, per mask
    OPS_TRACKING = 5    # per pasangan (deteksi x tracked object)

    def __init__(self, roi_list, num_masks_per_roi=2):
        # Jumlahkan piksel semua ROI — tidak termasuk area di luar ROI
        self.roi_pixels = sum(w * h for (_, _, w, h) in roi_list)
        self.num_masks  = num_masks_per_roi  # unripe + ripe

        # Akumulator statistik (diperbarui setiap frame)
        self.last_frame_flops    = 0
        self.total_flops         = 0
        self.frame_count         = 0
        self.avg_flops_per_frame = 0.0

        # Riwayat untuk rata-rata bergulir (100 frame terakhir)
        self._history = deque(maxlen=100)

    def compute(self, num_detections: int, num_tracked: int) -> dict:
        """
        Hitung FLOPs untuk satu frame (hanya operasi dalam ROI).

        Cakupan perhitungan:
          1. BGR→HSV konversi
          2. inRange masking
          3. findContours
          4. Tracking (jarak Euclidean)

        Parameters
        ----------
        num_detections : jumlah bounding box yang terdeteksi frame ini
        num_tracked    : jumlah objek aktif di tracker frame ini

        Returns
        -------
        dict dengan key: hsv, mask, contours, tracking, total
        """
        # 1. BGR→HSV — dilakukan pada setiap ROI sebelum masking
        f_hsv = int(self.roi_pixels * self.OPS_BGR2HSV)

        # 2. inRange masking — 2 mask (unripe + ripe) per ROI
        f_mask = int(self.roi_pixels * self.num_masks * self.OPS_INRANGE)

        # 3. findContours — per mask, per ROI
        f_contours = int(self.roi_pixels * self.num_masks * self.OPS_CONTOURS)

        # 4. Tracking — jarak Euclidean setiap deteksi vs setiap tracked obj
        f_tracking = int(num_detections * max(num_tracked, 1) * self.OPS_TRACKING)

        total = f_hsv + f_mask + f_contours + f_tracking

        # Update statistik
        self.last_frame_flops = total
        self.total_flops += total
        self.frame_count += 1
        self._history.append(total)
        self.avg_flops_per_frame = sum(self._history) / len(self._history)

        return {
            "hsv":      f_hsv,
            "mask":     f_mask,
            "contours": f_contours,
            "tracking": f_tracking,
            "total":    total,
        }

    def flops_per_second(self, fps: float) -> float:
        """FLOPs/detik = FLOPs_frame_ini × FPS saat ini."""
        return self.last_frame_flops * fps

    def avg_flops_per_second(self, fps: float) -> float:
        """FLOPs/detik menggunakan rata-rata bergulir."""
        return self.avg_flops_per_frame * fps

    @staticmethod
    def human_readable(flops: float) -> str:
        """Konversi angka FLOPs ke string dengan satuan (K/M/G/T)."""
        if flops >= 1e12:
            return f"{flops/1e12:.2f} TFLOPs"
        elif flops >= 1e9:
            return f"{flops/1e9:.2f} GFLOPs"
        elif flops >= 1e6:
            return f"{flops/1e6:.2f} MFLOPs"
        elif flops >= 1e3:
            return f"{flops/1e3:.2f} KFLOPs"
        return f"{flops:.0f} FLOPs"


flops_tracker = FlopsTracker(
    roi_list=[ROI_LEFT, ROI_RIGHT],
    num_masks_per_roi=2
)
# ─────────────────────────────────────────────


class TrackedObject:
    def __init__(self, x, y, obj_id, label, roi):
        self.id = obj_id
        self.positions = [(x, y)]
        self.last_seen = 0
        self.counted = False
        self.label = label
        self.roi = roi

    def update(self, x, y, label):
        self.positions.append((x, y))
        self.last_seen = 0
        self.label = label
        if len(self.positions) > 10:
            self.positions.pop(0)

    def last(self):
        return self.positions[-1]


def distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


prev_time = time.time()
print("Color Sorter Started")

try:
    while True:
        pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera, 200)
        mvsdk.CameraImageProcess(hCamera, pRawData, pFrameBuffer, FrameHead)
        mvsdk.CameraReleaseImageBuffer(hCamera, pRawData)

        if platform.system() == "Windows":
            mvsdk.CameraFlipFrameBuffer(pFrameBuffer, FrameHead, 1)

        frame_data = (mvsdk.c_ubyte * FrameHead.uBytes).from_address(pFrameBuffer)
        img = np.frombuffer(frame_data, dtype=np.uint8)
        img = img.reshape((FrameHead.iHeight, FrameHead.iWidth, 1 if modeMono else 3))

        if modeMono:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        detections = []

        for roi_name, roi in [("left", ROI_LEFT), ("right", ROI_RIGHT)]:
            x, y, w, h = roi
            roi_img = img[y:y + h, x:x + w]
            hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)

            mask_unripe = cv2.inRange(hsv, UNRIPE_HSV_LOWER, UNRIPE_HSV_UPPER)
            mask_ripe = cv2.inRange(hsv, RIPE_HSV_LOWER, RIPE_HSV_UPPER)

            for mask, label in [(mask_unripe, "unripe"), (mask_ripe, "ripe")]:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) > 300:
                        rx, ry, rw, rh = cv2.boundingRect(cnt)
                        cx = x + rx + rw // 2
                        cy = y + ry + rh // 2
                        detections.append((cx, cy, label, roi_name))
                        color = (0, 255, 0) if label == "unripe" else (0, 0, 255)
                        cv2.rectangle(img, (x + rx, y + ry), (x + rx + rw, y + ry + rh), color, 2)

        for cx, cy, label, roi in detections:
            matched = None
            min_dist = 999999
            for obj in tracked_objects:
                ox, oy = obj.last()
                d = distance((cx, cy), (ox, oy))
                if d < MAX_DISTANCE and d < min_dist:
                    min_dist = d
                    matched = obj
            if matched:
                matched.update(cx, cy, label)
            else:
                tracked_objects.append(
                    TrackedObject(cx, cy, object_id, label, roi)
                )
                object_id += 1

        for obj in tracked_objects:
            obj.last_seen += 1
        tracked_objects = [o for o in tracked_objects if o.last_seen < TIMEOUT_FRAMES]

        for obj in tracked_objects:
            if obj.counted or len(obj.positions) < 2:
                continue
            prev_y = obj.positions[-2][1]
            last_x, last_y = obj.positions[-1]
            if prev_y >= COUNT_LINE and last_y < COUNT_LINE:

                event = {
                    "time": time.time(),
                    "label": obj.label,
                    "roi": obj.roi
                }

                queue.append(event)

                if obj.roi == "left":
                    if obj.label == "unripe":
                        left_unripe += 1
                    else:
                        left_ripe += 1
                else:
                    if obj.label == "unripe":
                        right_unripe += 1
                    else:
                        right_ripe += 1

                obj.counted = True

        current_time = time.time()

        while len(queue) > 0:
            event = queue[0]
            dt = current_time - event["time"]

            if dt >= EJECT_DELAY:
                if event["roi"] == "left":
                    if event["label"] == "unripe":
                        trigger_relay(1, 0.4)
                else:
                    if event["label"] == "unripe":
                        trigger_relay(2, 0.4)

                queue.popleft()
            else:
                break

        now = time.time()
        fps = 1 / (now - prev_time)
        prev_time = now

        # ── Hitung FLOPs frame ini (ROI Kiri saja) ────
        flops_detail  = flops_tracker.compute(
            num_detections=len(detections),
            num_tracked=len(tracked_objects)
        )
        frame_flops   = flops_detail["total"]
        fps_flops     = flops_tracker.flops_per_second(fps)
        avg_fps_flops = flops_tracker.avg_flops_per_second(fps)
        # ───────────────────────────────────────────────

        cv2.rectangle(img,
                      (ROI_LEFT[0], ROI_LEFT[1]),
                      (ROI_LEFT[0] + ROI_LEFT[2], ROI_LEFT[1] + ROI_LEFT[3]),
                      (255, 0, 0), 2)
        cv2.rectangle(img,
                      (ROI_RIGHT[0], ROI_RIGHT[1]),
                      (ROI_RIGHT[0] + ROI_RIGHT[2], ROI_RIGHT[1] + ROI_RIGHT[3]),
                      (255, 0, 0), 2)
        cv2.line(img, (0, COUNT_LINE), (W, COUNT_LINE), (0, 0, 255), 3)

        # ── Info counter kiri ──────────────────────────
        cv2.putText(img, f"LEFT MENTAH:{left_unripe}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"LEFT MATANG:{left_ripe}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(img, f"RIGHT MENTAH:{right_unripe}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"RIGHT MATANG:{right_ripe}", (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ── FPS ───────────────────────────────────────
        cv2.putText(img, f"FPS:{int(fps)}", (1050, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # ── Overlay FLOPs (pojok kanan bawah) — ROI Kiri ──
        flops_lines = [
            f"== FLOPs ROI Kiri (450x1024) ==",
            f"HSV Conv  : {FlopsTracker.human_readable(flops_detail['hsv'])}",
            f"Masking   : {FlopsTracker.human_readable(flops_detail['mask'])}",
            f"Contours  : {FlopsTracker.human_readable(flops_detail['contours'])}",
            f"Tracking  : {FlopsTracker.human_readable(flops_detail['tracking'])}",
            f"Frame tot : {FlopsTracker.human_readable(frame_flops)}",
            f"FLOPs/sec : {FlopsTracker.human_readable(fps_flops)}",
            f"Avg /sec  : {FlopsTracker.human_readable(avg_fps_flops)}",
            f"Total akm : {FlopsTracker.human_readable(flops_tracker.total_flops)}",
        ]
        line_h = 28
        panel_x = W - 420
        panel_y = H - (len(flops_lines) * line_h + 20)

        # Background semi-transparan untuk panel FLOPs
        overlay = img.copy()
        cv2.rectangle(overlay,
                      (panel_x - 8, panel_y - 20),
                      (W - 5, H - 5),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

        for i, line in enumerate(flops_lines):
            cv2.putText(img, line,
                        (panel_x, panel_y + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)
        # ───────────────────────────────────────────────

        cv2.imshow("Color Sorter", cv2.resize(img, (640, 512)))
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            left_unripe = 0
            left_ripe = 0
            right_unripe = 0
            right_ripe = 0
            tracked_objects.clear()
            queue.clear()
            # Reset FLOPs tracker juga
            flops_tracker.total_flops = 0
            flops_tracker.frame_count = 0
            flops_tracker._history.clear()
            print("Counter & FLOPs reset.")

        if key == 27:
            break

finally:
    relay_on(1)
    relay_on(2)
    relay_client.close()
    mvsdk.CameraUnInit(hCamera)
    mvsdk.CameraAlignFree(pFrameBuffer)
    cv2.destroyAllWindows()

    # ── Cetak ringkasan FLOPs ke terminal saat keluar ──
    print("\n===== RINGKASAN FLOPs =====")
    print(f"Total frame diproses : {flops_tracker.frame_count}")
    print(f"Total FLOPs akumulatif: {FlopsTracker.human_readable(flops_tracker.total_flops)}")
    if flops_tracker.frame_count > 0:
        avg = flops_tracker.total_flops / flops_tracker.frame_count
        print(f"Rata-rata FLOPs/frame : {FlopsTracker.human_readable(avg)}")
    print("===========================\n")