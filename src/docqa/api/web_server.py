"""Serve the web chat on its own port using a running DocQA API."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from docqa.legal import render_citations


def mount_web_ui(app: FastAPI) -> None:
    web_dir = Path(__file__).with_name("web")
    app.mount("/web", StaticFiles(directory=web_dir), name="web")

    @app.get("/", include_in_schema=False)
    def web_chat() -> FileResponse:
        return FileResponse(web_dir / "index.html", media_type="text/html")


def create_web_app(api_url: str) -> FastAPI:
    app = FastAPI(title="Land Law RAG")
    mount_web_ui(app)
    api_url = api_url.rstrip("/")

    async def forward(
        method: str, path: str, *, data: bytes | None = None, legal_citations: bool = False
    ) -> Response:
        try:
            async with httpx.AsyncClient(timeout=190.0, trust_env=False) as client:
                response = await client.request(
                    method,
                    f"{api_url}{path}",
                    content=data,
                    headers={"Content-Type": "application/json"} if data is not None else None,
                )
        except httpx.RequestError:
            return JSONResponse({"detail": "Không kết nối được API Land Law RAG."}, status_code=502)

        if legal_citations and response.is_success:
            result = response.json()
            result["answer"] = render_citations(result["answer"], result["sources"])
            return JSONResponse(result, status_code=response.status_code)
        return Response(
            response.content, status_code=response.status_code, media_type="application/json"
        )

    @app.get("/stats")
    @app.get("/legal/outline")
    async def catalog(request: Request) -> Response:
        return await forward("GET", request.url.path)

    @app.get("/legal/articles/{number}")
    async def article(number: int) -> Response:
        return await forward("GET", f"/legal/articles/{number}")

    @app.post("/conversation")
    async def conversation(request: Request, legal_citations: bool = False) -> Response:
        return await forward(
            "POST", "/conversation", data=await request.body(), legal_citations=legal_citations
        )

    @app.delete("/conversation/{session_id}")
    async def forget(session_id: str) -> Response:
        return await forward("DELETE", f"/conversation/{quote(session_id, safe='')}")

    return app
