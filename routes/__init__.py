from fastapi import FastAPI

from .wlp_dc import wlp_dc_router

def register_routers(app: FastAPI):
    app.include_router(wlp_dc_router, prefix="/wl")