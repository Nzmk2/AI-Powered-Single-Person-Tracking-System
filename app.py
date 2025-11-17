import base64
import os
import time
from typing import Optional
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from tracker import EnhancedSinglePersonTracker

SECRET_TOKEN = "carrymate"
SHOW_WINDOW = True
WINDOW_NAME = "AI Server View"

TARGET_FPS = int(os.getenv("AI_TARGET_FPS", "30"))
TARGET_JPEG_QUALITY = int(os.getenv("AI_TARGET_JPEG_QUALITY", "90"))


class TrackerServer:
    def __init__(self):
        self.tracker = EnhancedSinglePersonTracker(
            camera_index=0,
            yolo_weights="yolov8n.pt",
            arduino_port=None,
            baud_rate=9600,
        )

    def process(self, frame: np.ndarray):
        # Process and return both the overlay image and a result snapshot
        out_frame = self.tracker.process_frame(frame)
        snapshot = self.tracker.get_result_snapshot(out_frame)
        return out_frame, snapshot

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tracker_server = TrackerServer()

@app.get("/")
async def index():
    return HTMLResponse("<h3>AI Tracking WebSocket server is running.</h3>")

@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket, token: Optional[str] = Query(default=None)):
    global SHOW_WINDOW
    await websocket.accept()
    if token != SECRET_TOKEN:
        await websocket.send_json({"type": "hello_ack", "status": "unauthorized"})
        await websocket.close()
        return
    await websocket.send_json({
        "type": "hello_ack",
        "status": "ok",
        "server_ts": time.time(),
        "config": {"expect_fps": TARGET_FPS, "jpeg_quality": TARGET_JPEG_QUALITY}
    })

    try:
        last_set_sent = 0.0
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")

            if mtype == "heartbeat" or mtype == "hello":
                continue

            if mtype == "frame":
                b64 = msg.get("data", "")
                if not b64:
                    continue
                jpg = base64.b64decode(b64)
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                out_frame, result = tracker_server.process(frame)

                if SHOW_WINDOW:
                    try:
                        cv2.imshow(WINDOW_NAME, out_frame)
                        if cv2.waitKey(1) & 0xFF == 27:
                            cv2.destroyWindow(WINDOW_NAME)
                            SHOW_WINDOW = False
                    except Exception:
                        pass

                await websocket.send_json({
                    "type": "result",
                    "frame_id": msg.get("frame_id"),
                    "ts": time.time(),
                    **result
                })

                now = time.time()
                if now - last_set_sent > 2.0:
                    await websocket.send_json({
                        "type": "set",
                        "fps": TARGET_FPS,
                        "jpeg_quality": TARGET_JPEG_QUALITY,
                        "imgsz": tracker_server.tracker.input_size,
                        "skip": tracker_server.tracker.skip_detection_frames
                    })
                    last_set_sent = now

            elif mtype == "command":
                name = msg.get("name")
                if name == "reset_target":
                    tracker_server.tracker.reset_target()
                elif name == "force_new_target":
                    tracker_server.tracker.force_new_target()
                await websocket.send_json({"type": "command_ack", "name": name, "ts": time.time()})

            else:
                await websocket.send_json({"type": "error", "message": f"unknown type {mtype}"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
        try:
            await websocket.close()
        except Exception:
            pass

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)