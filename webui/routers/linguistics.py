from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter()


@router.get("/linguistics/", response_class=HTMLResponse)
async def room(request: Request) -> HTMLResponse:
    """Serve the static linguistics room without reading the library database."""
    return request.app.state.templates.TemplateResponse(
        request,
        "linguistics.html",
        {"title": "Linguistics"},
    )
