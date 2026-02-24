import asyncio
import io
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

from frame_msg import FrameMsg, RxPhoto, RxTap, TxCode, TxCaptureSettings


# =============================
# CONFIG
# =============================
DEBUG = True
SAVE_GRAY_DEBUG = True
SAVE_ANNOTATED_DEBUG = True
PRINT_ALL_TAGS = True

TAG_SIZE_M = 0.08            # <-- IMPORTANT: set to your printed tag size (meters)
TARGET_TAG_ID = None         # set to an int to lock onto one tag; None = use first detection

CAPTURE_RES = 512
CAPTURE_QUALITY_INDEX = 0
CAPTURE_PAN = -40

# Approx intrinsics (good enough to start). You can refine later with calibration.
# For ~512px width/height, these guesses are reasonable.
FX = 500.0
FY = 500.0
CX = 256.0
CY = 256.0

# Some firmware reports double tap as 2; others as two 1s close together.
DOUBLE_TAP_WINDOW_S = 0.35

# Plot settings
TRAIL_LEN = 80
AXIS_LIMIT_M = 2.5


# =============================
# DEBUG HELPERS
# =============================
def dbg(msg: str):
    if DEBUG:
        print(f"[DEBUG] {msg}")


def lua_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")[:32]


async def show_text(frame, msg: str):
    lua = f"""
frame.display.text('{msg}')
frame.display.show()
"""
    # Do not wait for print ack while app loop is active
    await frame.send_lua(lua, await_print=False)


# =============================
# APRILTAG + PNP
# =============================
def detect_apriltags(gray: np.ndarray):
    """
    Uses pupil_apriltags. Make sure it's installed:
      pip install pupil-apriltags
    """
    from pupil_apriltags import Detector
    det = Detector(families="tag36h11")  # force common family
    return det.detect(gray, estimate_tag_pose=False)


def get_camera_matrix(img_w: int, img_h: int) -> np.ndarray:
    # If your image isn't 512x512, CX/CY guesses may be off.
    # We'll adjust cx/cy dynamically based on actual size if they look wrong:
    cx = CX if abs(CX - img_w / 2) < img_w * 0.25 else img_w / 2
    cy = CY if abs(CY - img_h / 2) < img_h * 0.25 else img_h / 2
    return np.array([[FX, 0, cx],
                     [0, FY, cy],
                     [0,  0,  1]], dtype=np.float64)


def tag_object_points(tag_size_m: float) -> np.ndarray:
    s = tag_size_m / 2.0
    return np.array([
        [-s,  s, 0],
        [ s,  s, 0],
        [ s, -s, 0],
        [-s, -s, 0],
    ], dtype=np.float64)


def solve_pnp(det, img_w: int, img_h: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    corners = np.array(det.corners, dtype=np.float64)  # (4,2)
    K = get_camera_matrix(img_w, img_h)
    dist = np.zeros((4, 1), dtype=np.float64)
    obj = tag_object_points(TAG_SIZE_M)

    ok, rvec, tvec = cv2.solvePnP(
        objectPoints=obj,
        imagePoints=corners,
        cameraMatrix=K,
        distCoeffs=dist,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    return rvec, tvec


def invert_pose(rvec: np.ndarray, tvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(rvec)
    R_inv = R.T
    t_inv = -R_inv @ tvec
    return R_inv, t_inv


def yaw_from_R(R: np.ndarray) -> float:
    # Approx yaw assuming y-up
    yaw = np.arctan2(R[0, 2], R[2, 2])
    return float(np.degrees(yaw))


@dataclass
class Pose2D:
    x: float
    z: float
    yaw_deg: Optional[float] = None
    tag_id: Optional[int] = None


class DoubleTapDetector:
    def __init__(self, window_s: float):
        self.window_s = window_s
        self.last_single = 0.0

    def is_double(self, tap_count: int) -> bool:
        now = time.time()
        if tap_count == 2:
            self.last_single = 0.0
            return True
        if tap_count == 1:
            if now - self.last_single <= self.window_s:
                self.last_single = 0.0
                return True
            self.last_single = now
        return False


# =============================
# PLOT
# =============================
def setup_plot():
    plt.ion()
    fig, ax = plt.subplots()
    ax.set_title("Bird’s-eye view (relative to AprilTag)")
    ax.set_xlabel("x (m)  [left/right]")
    ax.set_ylabel("z (m)  [forward/back]")
    ax.set_xlim(-AXIS_LIMIT_M, AXIS_LIMIT_M)
    ax.set_ylim(-AXIS_LIMIT_M, AXIS_LIMIT_M * 2)  # allow a little negative too
    ax.grid(True)

    # Tag origin
    ax.scatter([0], [0], marker="s", s=80, label="Tag (origin)")

    cam_point, = ax.plot([], [], marker="o", linestyle="None", label="Camera")
    trail_line, = ax.plot([], [], linestyle="-", linewidth=1, label="Trail")
    heading_line, = ax.plot([], [], linewidth=2, label="Heading")

    ax.legend(loc="upper right")
    fig.canvas.draw()
    fig.canvas.flush_events()
    return fig, ax, cam_point, trail_line, heading_line


def update_plot(cam_point, trail_line, heading_line, trail: deque, pose: Optional[Pose2D]):
    if pose is None:
        plt.pause(0.001)
        return

    xs = [p[0] for p in trail]
    zs = [p[1] for p in trail]

    cam_point.set_data([pose.x], [pose.z])
    trail_line.set_data(xs, zs)

    if pose.yaw_deg is not None:
        length = 0.25
        yaw = np.radians(pose.yaw_deg)
        hx = pose.x + length * np.sin(yaw)
        hz = pose.z + length * np.cos(yaw)
        heading_line.set_data([pose.x, hx], [pose.z, hz])

    plt.pause(0.001)


# =============================
# MAIN
# =============================
async def main():
    frame = FrameMsg()
    out_dir = Path("captured")
    out_dir.mkdir(exist_ok=True)

    double_tap = DoubleTapDetector(DOUBLE_TAP_WINDOW_S)

    fig, ax, cam_point, trail_line, heading_line = setup_plot()
    trail = deque(maxlen=TRAIL_LEN)
    last_pose: Optional[Pose2D] = None

    rx_photo = RxPhoto()
    rx_tap = RxTap()

    try:
        dbg("Connecting to Frame…")
        await frame.connect()

        frame.attach_print_response_handler()
        
        print("Connected to Frame")

        dbg("Uploading stdlua libs…")
        await frame.upload_stdlua_libs(lib_names=["data", "code", "camera", "audio", "tap"])
        dbg("Uploading combined Lua app…")
        await frame.upload_frame_app(local_filename="lua/cam_tap_frame_app.lua")

        # Important: don't block on prints
        dbg("Starting frame app (await_print=False)…")
        # confirm the Lua app actually started
        await frame.start_frame_app(await_print=True)
        await asyncio.sleep(0.5)

        dbg("Attaching RxPhoto and RxTap…")
        photo_queue = await rx_photo.attach(frame)
        tap_queue = await rx_tap.attach(frame)

        dbg("Subscribing to camera + taps…")
        # Only taps subscription is needed for this project
        await frame.send_message(0x10, TxCode(value=1).pack())

        await show_text(frame, "Double-tap to scan")
        print("Ready. Double-tap -> capture -> detect -> update plot.")
        dbg(f"TAG_SIZE_M={TAG_SIZE_M}, TARGET_TAG_ID={TARGET_TAG_ID}")

        capture_msg = TxCaptureSettings(
            resolution=CAPTURE_RES,
            quality_index=CAPTURE_QUALITY_INDEX,
            pan=CAPTURE_PAN
        ).pack()

        while True:
            # keep plot alive even without detections
            update_plot(cam_point, trail_line, heading_line, trail, last_pose)

            # wait briefly for taps
            try:
                tap_count = await asyncio.wait_for(tap_queue.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue

            dbg(f"Tap event received: {tap_count}")
            if not double_tap.is_double(tap_count):
                continue

            # Capture image
            await show_text(frame, "Capturing…")
            dbg("Sending capture message…")
            await frame.send_message(0x0D, capture_msg)

            dbg("Waiting for photo bytes…")
            jpeg_bytes = await asyncio.wait_for(photo_queue.get(), timeout=10.0)
            dbg(f"Got jpeg bytes length={len(jpeg_bytes)}")

            image = Image.open(io.BytesIO(jpeg_bytes))
            dbg(f"PIL image mode={image.mode}, size={image.size}")

            ts = int(time.time())
            jpg_path = out_dir / f"capture_{ts}.jpg"
            image.save(jpg_path)
            dbg(f"Saved JPEG: {jpg_path}")

            gray_pil = image.convert("L")
            gray = np.array(gray_pil)
            h, w = gray.shape[:2]
            dbg(f"Gray image: h={h}, w={w}, dtype={gray.dtype}")

            if SAVE_GRAY_DEBUG:
                gray_path = out_dir / f"capture_{ts}_gray.png"
                gray_pil.save(gray_path)
                dbg(f"Saved gray: {gray_path}")

            # Detect AprilTags
            dbg("Running AprilTag detector…")
            try:
                dets = detect_apriltags(gray)
            except Exception as e:
                dbg(f"Detector exception: {e}")
                await show_text(frame, "Detector error")
                continue

            dbg(f"Detections returned: {len(dets)}")
            if not dets:
                await show_text(frame, "No tag found")
                dbg("No tags detected. Try closer/bigger tag/better lighting; ensure tag36h11.")
                continue

            # Print all detected tag IDs and quality info
            ids = []
            for i, d in enumerate(dets):
                tid = int(getattr(d, "tag_id", -1))
                ids.append(tid)
                if PRINT_ALL_TAGS:
                    dbg(
                        f" Det[{i}]: id={tid}, center={getattr(d,'center',None)}, "
                        f"hamming={getattr(d,'hamming',None)}, "
                        f"decision_margin={getattr(d,'decision_margin',None)}"
                    )
            dbg(f"Detected IDs: {ids}")

            # Choose detection
            chosen = None
            if TARGET_TAG_ID is None:
                chosen = dets[0]
                dbg(f"Choosing first detection id={int(chosen.tag_id)}")
            else:
                for d in dets:
                    if int(getattr(d, "tag_id", -1)) == int(TARGET_TAG_ID):
                        chosen = d
                        break
                dbg(f"TARGET_TAG_ID={TARGET_TAG_ID}, chosen={None if chosen is None else int(chosen.tag_id)}")

            if chosen is None:
                await show_text(frame, "Wrong tag")
                continue

            tag_id = int(chosen.tag_id)

            # Save annotated corners image
            if SAVE_ANNOTATED_DEBUG:
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                corners = np.array(chosen.corners, dtype=np.int32)
                cv2.polylines(bgr, [corners], isClosed=True, color=(255, 255, 255), thickness=2)
                for (x, y) in corners:
                    cv2.circle(bgr, (int(x), int(y)), 4, (255, 255, 255), -1)
                cv2.putText(bgr, f"id={tag_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                ann_path = out_dir / f"capture_{ts}_ann.png"
                cv2.imwrite(str(ann_path), bgr)
                dbg(f"Saved annotated: {ann_path}")

            # Pose estimation (PnP)
            dbg("Running solvePnP…")
            pnp = solve_pnp(chosen, w, h)
            if pnp is None:
                dbg("solvePnP failed. Likely intrinsics guess or corner ordering mismatch.")
                await show_text(frame, "PnP failed")
                continue

            rvec, tvec = pnp
            dbg(f"rvec={rvec.ravel()}")
            dbg(f"tvec={tvec.ravel()}")

            # Invert to get camera position in tag frame
            R_cam_to_tag, t_cam_in_tag = invert_pose(rvec, tvec)

            x = float(t_cam_in_tag[0])
            z = float(t_cam_in_tag[2])
            yaw = yaw_from_R(R_cam_to_tag)

            dbg(f"Camera in tag frame: x={x:.3f} m, z={z:.3f} m, yaw≈{yaw:.1f}°")

            last_pose = Pose2D(x=x, z=z, yaw_deg=yaw, tag_id=tag_id)
            trail.append((x, z))

            print(f"TAG {tag_id}: x={x:.3f} m, z={z:.3f} m, yaw≈{yaw:.1f}°")
            await show_text(frame, f"ID:{tag_id} x:{x:.2f} z:{z:.2f}")

    except KeyboardInterrupt:
        print("Stopping…")

    finally:
        dbg("Cleaning up…")
        try:
            await frame.send_message(0x10, TxCode(value=0).pack())
        except Exception:
            pass

        try:
            rx_photo.detach(frame)
        except Exception:
            pass

        try:
            rx_tap.detach(frame)
        except Exception:
            pass

        try:
            await frame.stop_frame_app()
        except Exception:
            pass

        try:
            await frame.disconnect()
        except Exception:
            pass

        print("Disconnected cleanly")


if __name__ == "__main__":
    asyncio.run(main())