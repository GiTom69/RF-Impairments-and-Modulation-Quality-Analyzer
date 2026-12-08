from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rf_analyzer.engine import PipelineEngine, get_registry_metadata

app = FastAPI(title="RF Impairments & Modulation Quality Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/registry")
def registry() -> dict[str, Any]:
    return {"blocks": get_registry_metadata()}


@app.websocket("/ws/pipeline")
async def pipeline_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    engine = PipelineEngine()
    await websocket.send_json({
        **engine.run(),
        "type": "init",
        "registry": get_registry_metadata(),
    })

    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action")
            try:
                if action == "add_block":
                    engine.add_block(str(msg["block_type"]), msg.get("position"))
                elif action == "remove_block":
                    engine.remove_block(str(msg["instance_id"]))
                elif action == "move_block":
                    engine.move_block(str(msg["instance_id"]), str(msg["direction"]))
                elif action == "reorder_block":
                    engine.reorder_block(str(msg["instance_id"]), int(msg["target_index"]))
                elif action == "set_param":
                    engine.set_param(str(msg["instance_id"]), str(msg["name"]), msg["value"])
                elif action == "set_viz":
                    engine.set_viz(str(msg["instance_id"]), str(msg["viz_type"]), bool(msg["enabled"]))
                elif action == "select_block":
                    engine.selected_block_id = str(msg["instance_id"])
                elif action == "get_state":
                    pass
                else:
                    await websocket.send_json({"type": "error", "message": f"Unknown action: {action!r}"})
                    continue
                await websocket.send_json(engine.run())
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _assets = _FRONTEND_DIST / "assets"
    if _assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    uvicorn.run("rf_analyzer.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
