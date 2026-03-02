import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from dotenv import load_dotenv

load_dotenv()

from api import diagnose, knowledge, tools

app = FastAPI(
    title="DiagAgent-ML",
    description="基于大语言模型的模型训练与推理平台故障诊断系统",
    version="1.0.0"
)

app.include_router(diagnose.router, prefix="/api/diagnose", tags=["诊断"])
app.include_router(knowledge.router, prefix="/api/knowledge", tags=["知识库"])
app.include_router(tools.router, prefix="/api/tools", tags=["工具"])

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return """
    <html>
        <head><title>DiagAgent-ML</title></head>
        <body>
            <h1>DiagAgent-ML - 模型训练与推理平台故障诊断系统</h1>
            <p>API 文档: <a href="/docs">/docs</a></p>
        </body>
    </html>
    """

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
