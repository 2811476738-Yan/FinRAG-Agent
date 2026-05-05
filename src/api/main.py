from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from src.api.endpoints import router
from pathlib import Path

app = FastAPI(title="FinRAG Agent Investment System", version="1.0.0")

app.include_router(router)

frontend_dir = Path(__file__).parent.parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=frontend_dir / "static"), name="static")
    
    @app.get("/", response_class=HTMLResponse)
    async def read_root():
        index_path = frontend_dir / "index.html"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                return f.read()
        return "<h1>FinRAG Agent Investment System</h1>"

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
