import cv2
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from core.detection import SurveillanceEngine
import threading
import json
import os
import numpy as np
import time

app = FastAPI()

# Global state
engine = SurveillanceEngine()
# Camera object and index. Use None when no camera is available.
camera = None
camera_index = None
camera_lock = threading.Lock()
connected_clients = set()
latest_frame = None
pending_alerts = []

def thread_safe_alert_callback(alert):
    pending_alerts.append(alert)
    # Also log alerts to the terminal with a timestamp for visibility
    ts = alert.get("timestamp", time.strftime("%H:%M:%S"))
    print(f"[ALERT {ts}] {alert.get('type','')}: {alert.get('message','')}")

engine.set_alert_callback(thread_safe_alert_callback)


def _available_backends():
    # Prefer DirectShow on Windows, fall back to default
    backends = []
    if hasattr(cv2, 'CAP_DSHOW'):
        backends.append(cv2.CAP_DSHOW)
    if hasattr(cv2, 'CAP_MSMF'):
        backends.append(cv2.CAP_MSMF)
    backends.append(cv2.CAP_ANY)
    return backends


def open_camera(preferred_index: int | None = 0, max_index: int = 4):
    """Try to open a camera. On Windows prefer CAP_DSHOW. Returns (cap, index) or (None, None)."""
    backends = _available_backends()

    # If a specific index is requested, try it first with preferred backends.
    indices = [preferred_index] if preferred_index is not None else []
    indices += [i for i in range(0, max_index + 1) if i not in indices]

    for idx in indices:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
            except Exception:
                # Some OpenCV builds may not accept the backend arg; retry without it
                try:
                    cap = cv2.VideoCapture(idx)
                except Exception:
                    continue

            # small pause to let the camera initialize
            time.sleep(0.2)
            if cap.isOpened():
                print(f"[main] Opened camera index={idx} backend={backend}")
                return cap, idx
            else:
                try:
                    cap.release()
                except Exception:
                    pass

    print("[main] No camera could be opened")
    return None, None


def capture_loop():
    """Read frames from the current camera (if any), process them, and expose as JPEG bytes.
    If no camera is available we emit a placeholder image with diagnostics."""
    global latest_frame
    while engine.is_running:
        with camera_lock:
            cap = camera

        success = False
        frame = None

        if cap is not None and getattr(cap, 'isOpened', lambda: False)():
            try:
                success, frame = cap.read()
            except Exception as e:
                print(f"[main] Exception while reading camera: {e}")
                success = False

        if not success or frame is None:
            # Placeholder image
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Webcam Not Found", (50, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            # don't spin too fast when no camera
            time.sleep(1)

        processed_frame = engine.process_frame(frame)
        try:
            _, buffer = cv2.imencode('.jpg', processed_frame)
            latest_frame = buffer.tobytes()
        except Exception as e:
            print(f"[main] Failed to encode frame: {e}")
            latest_frame = None


# Try to open a camera at startup
camera, camera_index = open_camera(0, max_index=4)

# Start capture loop
threading.Thread(target=capture_loop, daemon=True).start()

@app.get("/video_feed")
async def video_feed():
    async def generate():
        while True:
            if latest_frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
            await asyncio.sleep(0.03)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            if pending_alerts:
                alert = pending_alerts.pop(0)
                await websocket.send_text(json.dumps(alert))
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        connected_clients.remove(websocket)

# Serve static files from the new app/static location
static_path = os.path.join(os.path.dirname(__file__), "static")
app.mount("/", StaticFiles(directory=static_path, html=True), name="static")


@app.get("/camera/status")
async def camera_status():
    """Return the current camera index and whether it's opened."""
    with camera_lock:
        cap = camera
        idx = camera_index

    opened = bool(cap is not None and getattr(cap, 'isOpened', lambda: False)())
    return {"index": idx, "opened": opened}


@app.post("/camera/switch")
async def camera_switch(index: int):
    """Switch to a different camera index at runtime. Returns new status.

    Example: POST /camera/switch?index=1
    """
    global camera, camera_index

    # Try to open requested index only
    new_cap, new_idx = open_camera(preferred_index=index, max_index=index)
    if new_cap is None:
        raise HTTPException(status_code=404, detail=f"Camera index {index} could not be opened")

    with camera_lock:
        # release old camera
        try:
            if camera is not None:
                camera.release()
        except Exception:
            pass
        camera = new_cap
        camera_index = new_idx

    return {"index": camera_index, "opened": True}


@app.on_event("shutdown")
def shutdown_event():
    """Clean up camera and engine on shutdown."""
    print("[main] Shutdown initiated: releasing camera and stopping engine")
    engine.stop()
    with camera_lock:
        try:
            if camera is not None:
                camera.release()
                print(f"[main] Released camera index={camera_index}")
        except Exception as e:
            print(f"[main] Error releasing camera: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
