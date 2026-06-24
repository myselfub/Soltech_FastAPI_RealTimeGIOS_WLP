import uvicorn
from fastapi import FastAPI
import lifespan
from routes import register_routers
from utils import app_config

app: FastAPI = FastAPI(lifespan=lifespan.lifespan)

register_routers(app)

if __name__ == '__main__':
    _config: app_config.ConfigUtil = app_config.ConfigUtil()
    _config_config: dict = _config.get_configs().get('CONFIG')
    uvicorn.run(app, host="0.0.0.0", port=int(_config_config.get('PORT')))
