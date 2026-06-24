import asyncio
import datetime

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from utils import app_config
from utils import wlp

wlp_dc_router = APIRouter()

# lock = asyncio.Lock()
_datetime_format: str = '%Y-%m-%d %H:%M:%S'


class PredictModel(BaseModel):
    from_date: datetime.datetime
    to_date: datetime.datetime
    """ 대청댐 사용수량 00~24시(25건) """
    up_edqty: list
    """ 조정지 소수력방류량 00~24시(25건) """
    lw_edqty: list
    """ 조정지 기타유입량 00~24시(25건) """
    #lw_etciqty1: list
    """ 조정지 총방류량 00~24시(25건) """
    lw_tdqty: list
    """ 저수위 전일 24시(1건) """
    init_rwl: list


@wlp_dc_router.post('/predict/{dam_cd}')
async def water_level_predict(dam_cd: str, body_model: PredictModel):
    if dam_cd in app_config.ConfigUtil().get_result_column():
        return JSONResponse({"error": "Not found"}, status_code=status.HTTP_404_NOT_FOUND)

    _param_dict: dict = {
        'dam_cd': dam_cd,
        'from_date': body_model.from_date.strftime(_datetime_format),
        'to_date': body_model.to_date.strftime(_datetime_format),
        'up_edqty': body_model.up_edqty,
        'lw_edqty': body_model.lw_edqty,
        #'lw_etciqty1': body_model.lw_etciqty1,
        'lw_tdqty': body_model.lw_tdqty,
        'init_rwl': body_model.init_rwl
    }

    swl: wlp.WLP = wlp.WLP.get_instance()
    '''
    _result: list = swl.predict(dam_cd=dam_cd, from_date=_from_date, to_date=_to_date)
    '''
    # async with semaphore:
    loop = asyncio.get_event_loop()
    _result: list = await loop.run_in_executor(app_config.ConfigUtil().get_executor(), swl.predict, _param_dict)

    return JSONResponse({'data': _result}, status_code=status.HTTP_200_OK)
