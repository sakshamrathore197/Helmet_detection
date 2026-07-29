
import os
import shutil
import time

from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse, JSONResponse

from processor_core import HelmetMonitor, AlreadyRunningError

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Helmet Detection Dashboard")
monitor = HelmetMonitor(config_path=os.path.join(APP_DIR, "config.yaml"))


@app.get("/", response_class=HTMLResponse)
def dashboard():
    with open(os.path.join(APP_DIR, "dashboard.html")) as f:
        return f.read()


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename)
    dest_path = os.path.join(UPLOAD_DIR, f"{int(time.time())}_{safe_name}")
    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"video_path": dest_path, "filename": safe_name}


@app.post("/start")
def start_run(payload: dict = Body(...)):
    source_type = payload.get("source_type")

    try:
        if source_type == "upload":
            video_path = payload.get("video_path")
            if not video_path or not os.path.isfile(video_path):
                raise HTTPException(status_code=400, detail="video_path is missing or does not exist")
            run_id = monitor.start(video_path, "upload", source_label=os.path.basename(video_path))

        elif source_type == "webcam":
            camera_index = int(payload.get("camera_index", 0))
            run_id = monitor.start(camera_index, "webcam", source_label=f"Webcam {camera_index}")

        else:
            raise HTTPException(status_code=400, detail="source_type must be 'upload' or 'webcam'")

    except AlreadyRunningError as e:
        raise HTTPException(status_code=409, detail=str(e))

    return {"status": "started", "run_id": run_id}


@app.post("/stop")
def stop_run():
    stopped = monitor.stop()
    if not stopped:
        return {"status": "not_running"}
    return {"status": "stopping"}


@app.get("/status")
def status():
    return monitor.get_status()


@app.get("/events")
def events():
    return JSONResponse(monitor.get_events())


@app.get("/events.csv")
def events_csv():
    st = monitor.get_status()
    if not st["csv_path"] or not os.path.isfile(st["csv_path"]):
        raise HTTPException(status_code=404, detail="No events.csv yet for this run")
    return FileResponse(st["csv_path"], filename="events.csv", media_type="text/csv")


@app.get("/events.json")
def events_json():
    st = monitor.get_status()
    if not st["json_path"] or not os.path.isfile(st["json_path"]):
        raise HTTPException(status_code=404, detail="No events.json yet for this run")
    return FileResponse(st["json_path"], filename="events.json", media_type="application/json")


@app.get("/screenshot/{run_id}/{filename}")
def screenshot(run_id: str, filename: str):
    path = monitor.resolve_screenshot(run_id, filename)
    if not path:
        raise HTTPException(status_code=404, detail="Screenshot not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/video_feed")
def video_feed():
    def gen():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            frame = monitor.get_latest_jpeg()
            if frame is not None:
                yield boundary + frame + b"\r\n"
            time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")
