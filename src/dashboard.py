from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from metrics import metrics

app = FastAPI(title="Voice Agent Dashboard")

# Mount static files for CSS/JS
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up templates
templates = Jinja2Templates(directory="templates")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Render the dashboard page"""
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/metrics")
async def get_metrics():
    """API endpoint to fetch real-time metrics"""
    try:
        # Use snapshot helper to keep locking consistent
        return metrics.get_snapshot()
    except Exception as e:
        return {"error": str(e)}