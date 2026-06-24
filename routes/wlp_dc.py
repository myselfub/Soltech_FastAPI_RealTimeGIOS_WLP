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
    up_edqty: list
    up_tdqty: list
    use_co_qy: list
    last_rwl: float


@wlp_dc_router.post('/predict/{dam_cd}')
async def water_level_predict(dam_cd: str, body_model: PredictModel):
    if dam_cd in app_config.ConfigUtil().get_result_column():
        return JSONResponse({"error": "Not found"}, status_code=status.HTTP_404_NOT_FOUND)

    _config_model: dict = app_config.ConfigUtil().get_configs().get('MODEL')
    _key_list: list = _config_model.get('KEY_NAME')

    _param_dict: dict = {
        _key_list[0]: dam_cd,
        _key_list[1]: body_model.from_date.strftime(_datetime_format),
        _key_list[2]: body_model.to_date.strftime(_datetime_format),
        _key_list[3]: body_model.up_edqty,
        _key_list[4]: body_model.up_tdqty,
        _key_list[5]: body_model.use_co_qy,
        _key_list[6]: body_model.last_rwl
    }

    swl: wlp.WLP = wlp.WLP.get_instance()
    '''
    _result: list = swl.predict(dam_cd=dam_cd, from_date=_from_date, to_date=_to_date)
    '''
    # async with semaphore:
    loop = asyncio.get_event_loop()
    _result: list = await loop.run_in_executor(app_config.ConfigUtil().get_executor(), swl.predict, _param_dict)

    return JSONResponse({'data': _result}, status_code=status.HTTP_200_OK)
