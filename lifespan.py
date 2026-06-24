from fastapi import FastAPI
from contextlib import asynccontextmanager
import os

from utils import app_config, wlp


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger: app_config.LogUtil = app_config.LogUtil()
    config: app_config.ConfigUtil = app_config.ConfigUtil()
    #scheduler: app_config.Scheduler = app_config.Scheduler()

    logger.info(
        message=f'[{os.path.basename(__file__)}.{__name__}] 서버 시작중.'
    )

    wlp.WLP.get_instance()

    logger.info(
        message=f'[{os.path.basename(__file__)}.{__name__}] 서버 시작 완료.'
    )
    yield

    # TODO: DISCONNECT
    logger.info(
        message=f'[{os.path.basename(__file__)}.{__name__}] 서버 종료중.'
    )
