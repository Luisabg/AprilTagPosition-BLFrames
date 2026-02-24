import asyncio
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pupil_apriltags import Detector

from frame_msg import FrameMsg, RxPhoto, TxCaptureSettings


# ---------- Settings ----------
N_SAMPLES = 10
PAUSE_BETWEEN_S = 0.5

CAPTURE_RES = 512
CAPTURE_QUALITY_INDEX = 0
CAPTURE_PAN = -40

TAG_FAMILY = "tag36h11"
RUN_DETECTION = True  # set False if you only care about IO speed

OUT_DIR = Path("captured")
OUT_DIR.mkdir(exist_ok=True)


def detect_any_tag(pil_img: Image.Image):
    gray = np.array(pil_img.convert("L"))
    det = Detector(families=TAG_FAMILY)
    t0 = time.time()
    dets = det.detect(gray, estimate_tag_pose=False)
    t1 = time.time()
    ids = [int(d.tag_id) for d in dets] if dets else []
    return (len(dets) > 0), ids, (t1 - t0)


def resolve_audio_video_app_path() -> str:
    candidates = [
        Path(__file__).resolve().parent / "frame_msg" / "lua" / "audio_video_frame_app.lua",
        Path(__file__).resolve().parent / "lua" / "audio_video_frame_app.lua",
    ]

    try:
        import frame_msg as frame_msg_pkg

        candidates.append(
            Path(frame_msg_pkg.__file__).resolve().parent / "lua" / "audio_video_frame_app.lua"
        )
    except Exception:
        pass

    for p in candidates:
        if p.exists():
            return str(p)

    raise FileNotFoundError(
        "Could not locate audio_video_frame_app.lua. Tried:\n"
        + "\n".join(f" - {p}" for p in candidates)
    )


async def main():
    frame = FrameMsg()
    rx_photo = RxPhoto()

    cap_times = []
    det_times = []
    found_count = 0
    ok_count = 0
    fail_count = 0

    try:
        await frame.connect()
        print("Connected to Frame")

        await frame.upload_stdlua_libs(lib_names=["data", "code", "camera"])
        app_path = resolve_audio_video_app_path()
        await frame.upload_frame_app(local_filename=app_path)

        frame.attach_print_response_handler()
        await frame.start_frame_app()

        photo_queue = await rx_photo.attach(frame)

        capture_msg = TxCaptureSettings(
            resolution=CAPTURE_RES,
            quality_index=CAPTURE_QUALITY_INDEX,
            pan=CAPTURE_PAN
        ).pack()

        print(f"Running camera-only benchmark N={N_SAMPLES}")

        for i in range(N_SAMPLES):
            print(f"\nSample {i+1}/{N_SAMPLES}")
            try:
                t0 = time.time()

                # IMPORTANT: in your working scripts you used send_message(0x0D, capture_bytes)
                await frame.send_message(0x0D, capture_msg)

                jpeg_bytes = await asyncio.wait_for(photo_queue.get(), timeout=10.0)
                t1 = time.time()

                cap_dt = t1 - t0
                cap_times.append(cap_dt)
                ok_count += 1

                img = Image.open(io.BytesIO(jpeg_bytes))
                ts = int(time.time())
                path = OUT_DIR / f"bench_cam_{ts}.jpg"
                img.save(path)

                print(f"  capture+transfer: {cap_dt:.3f}s, bytes={len(jpeg_bytes)}, size={img.size}")
                print(f"  saved: {path}")

                if RUN_DETECTION:
                    found, ids, det_dt = detect_any_tag(img)
                    det_times.append(det_dt)
                    found_count += int(found)
                    print(f"  detect: {det_dt:.3f}s, found={found}, ids={ids}")

                await asyncio.sleep(PAUSE_BETWEEN_S)

            except asyncio.TimeoutError:
                fail_count += 1
                print("  TIMEOUT waiting for photo")
            except Exception as e:
                fail_count += 1
                print(f"  ERROR: {e}")

        if ok_count > 0:
            avg_cap = sum(cap_times) / len(cap_times)
            fps = 1.0 / avg_cap if avg_cap > 0 else 0.0
        else:
            avg_cap = float("inf")
            fps = 0.0

        avg_det = (sum(det_times) / len(det_times)) if det_times else 0.0

        print("\n========== RESULTS ==========")
        print(f"ok captures:   {ok_count}/{N_SAMPLES}")
        print(f"failures:     {fail_count}/{N_SAMPLES}")
        if ok_count > 0:
            print(f"avg capture+transfer: {avg_cap:.3f}s  (~{fps:.2f} fps)")
        if RUN_DETECTION and det_times:
            print(f"avg detection time:   {avg_det:.3f}s")
            print(f"tag success rate:     {found_count}/{ok_count} = {found_count/ok_count*100:.1f}%")
        print("=============================")

    finally:
        try:
            rx_photo.detach(frame)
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