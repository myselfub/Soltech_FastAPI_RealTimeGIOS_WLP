import calendar
import datetime
import inspect
import json
import math
import os

import numpy
import pandas
from tensorflow.keras.layers import LSTM
from tensorflow.keras.models import load_model, Sequential

from utils import app_config
from utils import communication


class WLP:
    """ 저수위예측 """
    _instance = None
    __inited: bool = False
    historian: communication.Historian or None = None
    database: communication.Database or None = None
    model_dict: dict[Sequential] or None = None
    logger: app_config.LogUtil or None = None
    config: app_config.ConfigUtil or None = None
    key_list: list or None = None

    def __new__(cls, *args, **kwargs) -> _instance:
        """ 생성 """
        if cls._instance is None:
            cls._instance = super(WLP, cls).__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """ 초기화 """
        if not self.__inited:
            self.__class__.__inited = True
            self.logger: app_config.LogUtil = app_config.LogUtil()
            self.config: app_config.ConfigUtil = app_config.ConfigUtil()
            _config_model: dict = self.config.get_configs().get('MODEL')
            self.key_list: list = _config_model.get('KEY_NAME')

            # self.__historian_init()
            self.__database_init()
            self.__model_init()

    @classmethod
    def get_instance(cls) -> _instance:
        """ 객체 가져오기 """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """ 객체 재생성 """
        cls._instance = None
        cls.__inited = False
        cls._instance = cls()

    def __historian_init(self, historian_ip: str = None, historian_user: str = None, historian_password: str = None,
                         historian_local_time: str = None, historian_time_format: str = None) -> None:
        if (historian_ip in self.config.get_none_values()
                or historian_user in self.config.get_none_values()
                or historian_password in self.config.get_none_values()):
            _config_historian: dict = self.config.get_configs().get('HISTORIAN', {})
            historian_ip: str = _config_historian.get('IP')
            historian_user: str = _config_historian.get('USER')
            historian_password: str = _config_historian.get('PASSWORD')
            historian_local_time: str = _config_historian.get('LOCAL_TIME')
            historian_time_format: str = _config_historian.get('TIME_FORMAT')

        self.historian = communication.Historian(
            ip=historian_ip, user=historian_user, password=historian_password,
            local_time=historian_local_time,
            time_format=historian_time_format
        )
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Historian 초기화 완료'
        )

    def __database_init(self, max_connection: int = None, min_cache: int = None, max_cache: int = None,
                        max_share: int = None, blocking: bool = None, dsn: str = None,
                        ip: str = None, port: str = None, database: str = None, user: str = None,
                        password: str = None) -> None:
        """ Database 연결
            :return None
        """
        if (ip in self.config.get_none_values()
                or user in self.config.get_none_values()):
            _config_database: dict = app_config.ConfigUtil().get_configs().get('DATABASE', {})
            max_connection: int = int(f'{_config_database.get('MAX_CONNECTION')}')
            min_cache: int = int(f'{_config_database.get('MIN_CACHE')}')
            max_cache: int = int(f'{_config_database.get('MAX_CACHE')}')
            max_share: int = int(f'{_config_database.get('MAX_SHARE')}')
            blocking: bool = True
            dsn: str = _config_database.get('DSN')
            ip: str = _config_database.get('IP')
            port: str = _config_database.get('PORT')
            database: str = _config_database.get('DATABASE')
            user: str = _config_database.get('USER')
            password: str = _config_database.get('PASSWORD')
        try:
            self.database = communication.Database(max_connection, min_cache, max_cache, max_share, blocking, dsn, ip,
                                                   port, database, user, password)
            self.logger.info(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Database 초기화 완료'
            )
        except Exception as e:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Database Connect Error: {e}'
            )

    def __model_init(self, model_file_list: list = None) -> None:
        """ Model 불러오기
        :param model_file_list: 모델 파일명
        :return: None
        """
        if not model_file_list:
            _config_model: dict = self.config.get_configs().get('MODEL', {})
            _tag_names: list = json.loads(_config_model.get('TAG_NAMES'))
            _suffix: str = _config_model.get('SUFFIX')
            _path: str = _config_model.get('PATH')
            _root_path: str = self.config.get_root_directory()
            _model_path: str = os.path.join(_root_path, _path)
            model_file_list: list = []
            for _tag_name in _tag_names:
                _model_file_path: str = os.path.join(_model_path, f'{_tag_name[0]}.{_suffix}')
                model_file_list.append(_model_file_path)

        for _model_file in model_file_list:
            if not os.path.exists(_model_file):
                name_ext: tuple[str, str] = os.path.splitext(_model_file)
                name, ext = name_ext
                _model_file: str = name + '.keras'

            if os.path.exists(_model_file):
                try:
                    def LSTM_compat(*args, **kwargs):
                        """ LSTM 호환 래퍼: 알 수 없는/버전 차이 인자 제거
                        :param args:
                        :param kwargs:
                        :return:
                        """
                        for k in ["time_major", "implementation"]:
                            kwargs.pop(k, None)
                        return LSTM(*args, **kwargs)

                    _model: Sequential = load_model(_model_file, custom_objects={"LSTM": LSTM_compat}, compile=False)
                    _model.summary()
                    if not self.model_dict:
                        self.model_dict = {}

                    self.model_dict[os.path.basename(_model_file)] = _model
                except Exception as e:
                    self.logger.error(
                        message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Load Model Error: {_model_file}, {e}'
                    )
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model 초기화 완료'
        )

    def __historian_connect(self) -> None:
        """ Historian 연결
        :return None
        """
        try:
            _is_historian_connect = self.historian.connect()
            if _is_historian_connect:
                self.logger.info(
                    message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Historian Connect Success.'
                )
            else:
                self.logger.error(
                    message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Historian Connect Fail.'
                )

        except Exception as e:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Historian Connect Error: {e}'
            )

    def __historian_disconnect(self) -> None:
        """ Historian 연결 해제
        :return None
        """
        try:
            self.historian.disposed()
            self.historian = None
            self.logger.info(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Historian Disconnect Success.'
            )
        except Exception as e:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Error: {e}'
            )

    def __add_time(self, from_date: str = None, second_interval: int = 600) -> str:
        """ from으로부터 초 간격 시간 추가
        :param from_date: 시작 시간
        :param second_interval: 초 간격
        :return: 
        """
        _datetime_format: str = '%Y-%m-%d %H:%M:%S'
        _from_datetime: datetime.datetime = datetime.datetime.strptime(from_date, _datetime_format)
        _delta = datetime.timedelta(seconds=second_interval)
        _next_time_datetime = _from_datetime + _delta

        return _next_time_datetime.strftime(_datetime_format)

    def __create_time_range(self, from_date: str = None, to_date: str = None, second_interval: int = 600) -> dict:
        """ from부터 to까지의 시간 데이터 생성
        :param from_date: 시작 시간
        :param to_date: 종료 시간
        :param second_interval: 초 간격
        :return: dict
        """
        if from_date in self.config.get_none_values() or to_date in self.config.get_none_values():
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] from_date: {from_date} or to_date: {to_date} is None'
            )
            return {}
        _datetime_format: str = '%Y-%m-%d %H:%M:%S'
        _from_datetime: datetime.datetime = datetime.datetime.strptime(from_date, _datetime_format)
        _to_datetime: datetime.datetime = datetime.datetime.strptime(to_date, _datetime_format)
        _delta = datetime.timedelta(seconds=second_interval)

        _result: dict = {}
        _current_datetime: datetime.datetime = _from_datetime
        while _current_datetime <= _to_datetime:
            _key: str = _current_datetime.strftime(_datetime_format)
            _result[_key] = {
                'date': _current_datetime.strftime('%Y-%m-%d'),
                'time': _current_datetime.strftime('%H:%M:%S'),
                'quarter': (_current_datetime.month - 1) // 3 + 1
            }
            _current_datetime += _delta

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 시간 생성 완료: {from_date} ~ {to_date}, interval: {second_interval}s'
        )

        return _result

    def __bind_param_data(self, from_date: str = None, to_date: str = None, date_dict: dict = None,
                          up_edqty: list = None, up_tdqty: list = None, use_co_qy: list = None) -> dict:
        if from_date in self.config.get_none_values() or to_date in self.config.get_none_values():
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] from_date or to_date is None'
            )
            return {}

        _date_dict: dict = self.__create_time_range(from_date=from_date, to_date=to_date, second_interval=60 * 60)
        _date_list: list = list(_date_dict.keys())

        _data_result_dict: dict = {}
        for _index, _date_key in enumerate(_date_list):
            _data_result_dict[_date_key] = {
                'up_edqty': up_edqty[_index] if len(up_edqty) > _index else None,
                'up_tdqty': up_tdqty[_index] if len(up_tdqty) > _index else None,
                'use_co_qy': use_co_qy[_index] if len(use_co_qy) > _index else None
            }

        for _date_key in _data_result_dict:
            date_dict[_date_key].update(_data_result_dict[_date_key])

        return date_dict

    def __bind_historian_data(self, from_date: str = None, to_date: str = None, data_dict: dict or None = None) -> dict:
        """ Deprecated """
        if not data_dict:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] data_dict is None'
            )
            return {}

        _datetime_format: str = '%Y-%m-%d %H:%M:%S'
        _db_data_list: list[dict] = self.database.select(f"""SELECT
                datetime, up_tdqty, lw_tdqty, lw_rwl
            FROM
                [DBSCHEMA].TEST
            WHERE
                datetime >= '{from_date}' AND datetime < '{to_date}'""")

        for _db_data in _db_data_list:
            _key: str = _db_data.get('DATETIME').strftime(_datetime_format)
            if data_dict.get(_key):
                data_dict[_key]['up_tdqty'] = float(_db_data.get('UP_TDQTY'))
                data_dict[_key]['lw_tdqty'] = float(_db_data.get('LW_TDQTY'))
                data_dict[_key]['lw_rwl'] = float(_db_data.get('LW_RWL'))

        return data_dict

    def __historian_data(self, _tag_dict: dict):
        """ Deprecated """
        # TODO: 히스토리안 조회
        ''' {start: '', end: '', tagList: []}
        '''
        self.__historian_connect()
        _list_result: list[dict] = self.historian.fetch_values(dict_tag=_tag_dict)
        _list_search_result = []
        if _list_result:
            for _result in _list_result:
                _list_search_result_row = []
                for _column_name in app_config.ConfigUtil().get_result_column():
                    _data: str = _result.get(_column_name)
                    if _data is None:
                        _data = ''
                    if 'quality' in _column_name.lower() or 'conf' in _column_name.lower():
                        _data = 'Good' if _data == 100 else 'Bad'
                    _list_search_result_row.append(_data)
                _list_search_result.append(_list_search_result_row)

    def __normalization_calc(self, min_value: float = None, max_value: float = None, value: float = None) -> float:
        """ 정규화 계산
        :param min_value: 최솟값
        :param max_value: 최댓값
        :param value: 값
        :return:정규화된 값
        """
        if min_value in self.config.get_none_values() or value in self.config.get_none_values():
            return -1
        return float((value - min_value) / (max_value - min_value))

    def __cyclic_encoding(self, value: float = None, max_value: float = None, digit: int = None) -> tuple:
        """ 사이클링 인코딩
        :param value: 값
        :param max_value: 최댓값
        :param digit: 반올림 자리수
        :return: 사이클링 인코딩된 값
        """
        if value in self.config.get_none_values() or max_value in self.config.get_none_values():
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] value: {value} or max_value: {max_value} is None'
            )
            return ()
        radians: float = 2 * math.pi * value / max_value
        if digit in self.config.get_none_values():
            return math.sin(radians), math.cos(radians)
        else:
            return round(math.sin(radians), digit), round(math.cos(radians), digit)

    def __calc_delta_list(self, target_list: list) -> list:
        """ 앞 뒤 차이값 구하기
        :param target_list: 대상 리스트
        :return: 차이값 구해진 리스트
        """
        if not target_list:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] target_list is None'
            )
            return []

        result = []
        f = target_list[0]
        for v in target_list[1:]:
            result.append(round((f - v), 4))
            f = v
        return result

    def __data_preprocessing(self, data_dict: dict or None = None) -> pandas.DataFrame or None:
        """ 데이터 전처리
        :param data_dict: 데이터 dict
        :return: 전처리된 데이터프레임
        """
        if not data_dict:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] data_dict is None'
            )
            return None

        _config_model: dict = self.config.get_configs().get('MODEL', {})

        _keys = list(data_dict.keys())
        '''
        _time_zone: str = _config_model.get('TIME_ZONE')
        _from_date = _keys[0]
        _to_date = _keys[-1]
        _calc_from_date = self.__add_time(_from_date)
        _datetime_index: pandas.DatetimeIndex = pandas.date_range(start=_from_date, end=_to_date, freq="10min", tz=_time_zone, inclusive="both")
        _convert_datetime_index: pandas.core.indexes.base.Index = _datetime_index.tz_localize(None).strftime("%Y-%m-%d %H:%M")
        _data_frame: pandas.DataFrame = pandas.DataFrame({'Timestamp': _convert_datetime_index})
        _t = pandas.Series(_datetime_index, index=numpy.arange(len(_datetime_index)))
        '''

        _date_result: list = []
        _time_result: list = []
        _quarter_result: list = []

        _up_edqty_result: list = []
        _up_tdqty_result: list = []
        _last_rwl_result: list = []
        for _key, _value in data_dict.items():
            _date_datetime: datetime.datetime = datetime.datetime.strptime(_value.get('date'), '%Y-%m-%d')
            _date_result.append(self.__cyclic_encoding(_date_datetime.timetuple().tm_yday,
                                                       366 if calendar.isleap(_date_datetime.year) else 365))

            _time_datetime: datetime.datetime = datetime.datetime.strptime(_value.get('time'), '%H:%M:%S')
            _time_result.append(
                self.__cyclic_encoding(_time_datetime.hour * 3600 + _time_datetime.minute * 60 + _time_datetime.second,
                                       86400))

            _quarter_result.append(self.__cyclic_encoding(_value.get('quarter'), 4, 0))

            _up_edqty_result.append(_value.get(self.key_list[3]))
            _up_tdqty_result.append(_value.get(self.key_list[4]))
            _last_rwl_result.append(_value.get(self.key_list[5]))

        _up_tdqty_result = pandas.Series(pandas.Series(_up_tdqty_result).bfill().tolist()).ffill().tolist()
        _up_edqty_result = pandas.Series(pandas.Series(_up_edqty_result).bfill().tolist()).ffill().tolist()
        _last_rwl_result = pandas.Series(pandas.Series(_last_rwl_result).bfill().tolist()).ffill().tolist()

        _lw_rwl_delta_result: list = self.__calc_delta_list(_last_rwl_result)
        _lw_rwl_delta_result.insert(0, None)

        _data_frame: pandas.DataFrame = pandas.DataFrame({
            'Timestamp': _keys,
            'UP_EDQTY': numpy.array(_up_edqty_result, dtype=numpy.float32),
            'TD_QTY': numpy.array(_up_tdqty_result, dtype=numpy.float32),
            'LAST_RWL': numpy.array(_last_rwl_result, dtype=numpy.float32),
            'LW_RWL_DELTA': numpy.array(_lw_rwl_delta_result, dtype=numpy.float32),
            'Y_SIN': numpy.array([_date[0] for _date in _date_result], dtype=numpy.float32),
            'Y_cos': numpy.array([_date[1] for _date in _date_result], dtype=numpy.float32),
            'D_sin': numpy.array([_time[0] for _time in _time_result], dtype=numpy.int8),
            'D_cos': numpy.array([_time[1] for _time in _time_result], dtype=numpy.int8),
            'Q_sin': numpy.array([_quarter[0] for _quarter in _quarter_result], dtype=numpy.float32),
            'Q_cos': numpy.array([_quarter[1] for _quarter in _quarter_result], dtype=numpy.float32)
        })
        _data_frame.drop(_data_frame.index[0], inplace=True)
        __root_path: str = app_config.ConfigUtil().get_root_directory()
        __csv_path: str = os.path.join(__root_path, 'cyclic_features.csv')
        _data_frame.to_csv(__csv_path, index=False, encoding="utf-8-sig")

        _data_frame.drop(columns='Timestamp', inplace=True)

        _high_flag_value: float = float(_config_model.get('HIGH_FLAG_VALUE'))
        _data_frame['Q_high_flag'] = (_data_frame.get('UP_TDQTY') >= _high_flag_value).astype(int)

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 데이터 전처리 완료'
        )

        return _data_frame

    # noinspection PyMethodMayBeStatic
    def __minmax_n11n_safety_clac(self, values: numpy.ndarray, min_value: float or int,
                                  max_value: float or int) -> numpy:
        """ minmax값 정규화 안전하게 계산
        :param values: 값 목록
        :param min_value: 최솟값
        :param max_value: 최댓값
        :return: 정규화된 목록
        """
        if max_value - min_value == 0:
            return numpy.zeros_like(values, float)
        return numpy.clip((numpy.clip(values, min_value, max_value) - min_value) / (max_value - min_value), 0, 1,
                          dtype=numpy.float32)

    # noinspection PyMethodMayBeStatic
    def __minmax_den11n_safety_clac(self, values: numpy.ndarray, min_value: float or int,
                                    max_value: float or int) -> numpy:
        """ minmax값 정규화 해제 안전하게 계산
        :param values: 값 목록
        :param min_value: 최솟값
        :param max_value: 최댓값
        :return: 정규화 해제된 목록
        """
        return numpy.round(values * (max_value - min_value) + min_value, decimals=3)

    def __data_n11n(self, data_frame: pandas.DataFrame or None = None) -> pandas.DataFrame or None:
        """ 데이터 정규화
        :param data_frame: 데이터프레임
        :return: 정규화된 데이터프레임
        """
        if data_frame is None:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] data_frame is None'
            )
            return None
        _config_model: dict = self.config.get_configs().get('MODEL', {})
        _min_max_dict: dict = json.loads(_config_model.get('MIN_MAX'))

        _data_frame: pandas.DataFrame = data_frame.copy()
        for _key in _min_max_dict.keys():
            _min_value: float = float(_min_max_dict.get(_key)[0])
            _max_value: float = float(_min_max_dict.get(_key)[1])
            _data_frame[_key] = self.__minmax_n11n_safety_clac(values=_data_frame.get(_key).to_numpy(float),
                                                               min_value=_min_value,
                                                               max_value=_max_value)

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 정규화 완료'
        )

        return _data_frame

    def predict(self, param_dict: dict = None) -> list:
        _dam_cd: str = param_dict.get(self.key_list[0])
        _from_date: str = param_dict.get(self.key_list[1])
        _to_date: str = param_dict.get(self.key_list[2])
        _up_edqty: list = param_dict.get(self.key_list[3])
        _up_tdqty: list = param_dict.get(self.key_list[4])
        _use_co_qy: list = param_dict.get(self.key_list[5])
        _last_rwl: float = param_dict.get(self.key_list[6])
        if (_dam_cd in self.config.get_none_values()
                or _from_date in self.config.get_none_values()
                or _to_date in self.config.get_none_values()
                or _last_rwl in self.config.get_none_values()
        ):
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] ' \
                        f'{self.key_list[0]}: {_dam_cd}, {self.key_list[1]}: {_from_date} or {self.key_list[2]}: {_to_date} ' \
                        f'or {self.key_list[6]}: {_last_rwl} is None'
            )
            return []

        _data_dict: dict = self.__create_time_range(from_date=_from_date, to_date=_to_date, second_interval=10 * 60)
        _data_dict: dict = self.__bind_param_data(from_date=_from_date, to_date=_to_date, date_dict=_data_dict,
                                                  up_edqty=_up_edqty, up_tdqty=_up_tdqty, use_co_qy=_use_co_qy)
        # _data_dict: dict = self.__bind_historian_data(from_date=_from_date, to_date=_to_date, data_dict=_data_dict)
        _data_frame: pandas.DataFrame = self.__data_preprocessing(data_dict=_data_dict)

        _data_frame: pandas.DataFrame = self.__data_n11n(data_frame=_data_frame)

        _config_model: dict = self.config.get_configs().get('MODEL', {})
        _tag_names: list = json.loads(_config_model.get('TAG_NAMES'))
        _suffix: str = _config_model.get('SUFFIX')
        _min_max_dict: dict = json.loads(_config_model.get('MIN_MAX'))
        _lw_rwl_min_value: float = float(_min_max_dict.get('LW_RWL')[0])
        _lw_rwl_max_value: float = float(_min_max_dict.get('LW_RWL')[1])

        _predict_result: list = []
        for tag, in_length, out_length, offset in _tag_names:
            _model: Sequential = self.model_dict.get(f'{tag}.{_suffix}')
            if not _model:
                self.logger.error(
                    message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model Is Not Found Error: {tag}.{_suffix}'
                )
                continue

            _data_frame_list: list[numpy.ndarray] = [_data_frame.iloc[:].to_numpy()]
            _input_ndarray: numpy.ndarray = numpy.asarray(_data_frame_list, numpy.float32)
            _output_data: numpy.ndarray = _model.predict(_input_ndarray, batch_size=64, verbose=0)
            _output_n11n_data: numpy.ndarray = numpy.clip(_output_data, 0, 1)
            _predict_den11n_data = self.__minmax_den11n_safety_clac(values=_output_n11n_data,
                                                                    min_value=_lw_rwl_min_value,
                                                                    max_value=_lw_rwl_max_value)
            _predict_result.extend(_predict_den11n_data[0][5::6])

        _predict_result = [float(_data) for _data in _predict_result]
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 예측 완료'
        )

        return _predict_result
