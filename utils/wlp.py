import calendar
import datetime
import inspect
import math
import os
import time

import lightgbm
import numpy
import pandas

from utils import app_config


class WLP:
    """ 저수위예측 """
    _instance = None
    __inited: bool = False
    _model: lightgbm.Booster or None = None
    logger: app_config.LogUtil or None = None
    config: app_config.ConfigUtil or None = None

    FEATURE_COLS = [
        "LW_RWL",
        "NET_FLOW",
        "NET_FLOW_DIFF_10m",
        "NET_FLOW_DIFF_1H",

        # 미래 패턴 요약
        "NF_sum_0_6h",
        "NF_sum_6_12h",
        "NF_sum_12_18h",
        "NF_sum_18_24h",
        "NF_future_sum_0_24h",
        "NF_front_ratio_0_6h",
        "NF_front_ratio_0_12h",

        # ramp
        # "NF_ramp1h_max_up",
        # "NF_ramp1h_max_down",
    ]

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

    def __model_init(self, model_file_name: str = None) -> None:
        """ Model 불러오기
        :param model_file_name: 모델 파일명
        :return: None
        """
        _model_file: str = ''
        if model_file_name in self.config.get_none_values():
            _config_model: dict = self.config.get_configs().get('MODEL', {})
            _file_name: str = _config_model.get('FILE_NAME')
            _path: str = _config_model.get('PATH')
            _root_path: str = self.config.get_root_directory()
            _model_path: str = os.path.join(_root_path, _path)
            _model_file: str = os.path.join(_model_path, _file_name)
        else:
            _model_file: str = model_file_name

        if not os.path.exists(_model_file):
            name_ext: tuple[str, str] = os.path.splitext(_model_file)
            name, ext = name_ext
            _model_file: str = name + '.keras'

        if os.path.exists(_model_file):
            self._model: lightgbm.Booster = lightgbm.Booster(model_file=_model_file)
        else:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Load Model Error: {_model_file}'
            )

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model 초기화 완료'
        )

    def __add_time(self, from_date: str = None, second_interval: int = 600, is_add: bool = True) -> str:
        """ from으로부터 초 간격 시간 추가
        :param from_date: 시작 시간
        :param second_interval: 초 간격
        :return:
        """
        _datetime_format: str = '%Y-%m-%d %H:%M:%S'
        _from_datetime: datetime.datetime = datetime.datetime.strptime(from_date, _datetime_format)
        _delta = datetime.timedelta(seconds=second_interval)
        _next_time_datetime: datetime.datetime = _from_datetime
        if is_add:
            _next_time_datetime: datetime.datetime = _from_datetime + _delta
        else:
            _next_time_datetime: datetime.datetime = _from_datetime - _delta

        return _next_time_datetime.strftime(_datetime_format)

    def __create_time_range(self, from_date: str = None, to_date: str = None, second_interval: int = 600,
                            from_date_minus_second: int = 0) -> dict:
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
                'date': _current_datetime.strftime('%Y-%m-%d %H'),
                'time': _current_datetime.strftime('%H:%M:%S'),
                'quarter': (_current_datetime.month - 1) // 3 + 1
            }
            _current_datetime += _delta

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 시간 생성 완료: {from_date} ~ {to_date}, interval: {second_interval}s'
        )

        return _result

    def __bind_param_data(self, from_date: str = None, to_date: str = None, date_dict: dict = None,
                          up_edqty: list = None, lw_etciqty: list = None, lw_tdqty: list = None) -> dict:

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
                'UP_EDQTY': up_edqty[_index] if len(up_edqty) > _index else None,
                'LW_ETCIQTY': lw_etciqty[_index] if len(lw_etciqty) > _index else None,
                'LW_TDQTY': lw_tdqty[_index] if len(lw_tdqty) > _index else None
            }

        for _date_key in _data_result_dict:
            date_dict[_date_key].update(_data_result_dict[_date_key])

        return date_dict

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

        _keys: list = list(data_dict.keys())
        _date_result: list = []
        _time_result: list = []
        _quarter_result: list = []

        _up_edqty_result: list = []
        _lw_etciqty_result: list = []
        _lw_tdqty_result: list = []
        for _key, _value in data_dict.items():
            _date_datetime: datetime.datetime = datetime.datetime.strptime(_value.get('date'), '%Y-%m-%d %H')
            _date_result.append(self.__cyclic_encoding(_date_datetime.timetuple().tm_yday,
                                                       366 * 24 if calendar.isleap(_date_datetime.year) else 365 * 24))

            _time_datetime: datetime.datetime = datetime.datetime.strptime(_value.get('time'), '%H:%M:%S')
            _time_result.append(
                self.__cyclic_encoding(_time_datetime.hour * 3600 + _time_datetime.minute * 60 + _time_datetime.second,
                                       86400))

            _quarter_result.append(self.__cyclic_encoding(_value.get('quarter'), 4, 0))

            _up_edqty_result.append(_value.get('UP_EDQTY'))
            _lw_etciqty_result.append(_value.get('LW_ETCIQTY'))
            _lw_tdqty_result.append(_value.get('LW_TDQTY'))

        _up_edqty_result: list = pandas.Series(pandas.Series(_up_edqty_result).bfill().tolist()).ffill().tolist()
        _lw_etciqty_result: list = pandas.Series(pandas.Series(_lw_etciqty_result).bfill().tolist()).ffill().tolist()
        _lw_tdqty_result: list = pandas.Series(pandas.Series(_lw_tdqty_result).bfill().tolist()).ffill().tolist()

        _data_frame: pandas.DataFrame = pandas.DataFrame({
            'Timestamp': _keys,
            'UP_EDQTY': numpy.array(_up_edqty_result, dtype=numpy.float32),
            'LW_ETCIQTY': numpy.array(_lw_etciqty_result, dtype=numpy.float32),
            'LW_TDQTY': numpy.array(_lw_tdqty_result, dtype=numpy.float32),
            #'Y_sin': numpy.array([_date[0] for _date in _date_result], dtype=numpy.float32),
            #'Y_cos': numpy.array([_date[1] for _date in _date_result], dtype=numpy.float32),
            #'D_sin': numpy.array([_time[0] for _time in _time_result], dtype=numpy.int8),
            #'D_cos': numpy.array([_time[1] for _time in _time_result], dtype=numpy.int8),
            #'Q_sin': numpy.array([_quarter[0] for _quarter in _quarter_result], dtype=numpy.float32),
            #'Q_cos': numpy.array([_quarter[1] for _quarter in _quarter_result], dtype=numpy.float32)
        })

        #__root_path: str = app_config.ConfigUtil().get_root_directory()
        #__csv_path: str = os.path.join(__root_path, f'cyclic_features_{int(time.time())}.csv')
        #_data_frame.to_csv(__csv_path, index=False, encoding="utf-8-sig")

        # _data_frame.drop(columns='Timestamp', inplace=True)

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 데이터 전처리 완료'
        )

        return _data_frame

    def __wl_predict(self, data_frame: pandas.DataFrame or None = None,
                     init_rwl: list or None = None) -> numpy.ndarray or None:
        """ 수위 예측
        :param data_frame: 데이터프레임
        :return: 정규화된 데이터프레임
        """
        if data_frame is None:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] data_frame is None'
            )
            return None
        elif not init_rwl:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] init_rwl is None'
            )
            return None
        _config_model: dict = self.config.get_configs().get('MODEL', {})
        _EPS_FLOW: float = float(_config_model.get('EPS_FLOW'))
        _FLOW_ZERO_TH: float = float(_config_model.get('FLOW_ZERO_TH'))

        _current_rwl = init_rwl[0]

        _data_frame: pandas.DataFrame = data_frame.copy()
        _data_frame["NET_FLOW"] = _data_frame["UP_EDQTY"] + _data_frame["LW_ETCIQTY"] - _data_frame["LW_TDQTY"]
        _net_flow_all = _data_frame["NET_FLOW"].to_numpy()

        # ----------------------------
        # 2) 현재 시점 = 뒤에서 145번째 row
        # ----------------------------
        # df: idx [0 ... 149]
        # 미래 144건 = df.iloc[-144:] = 144건
        # 현재 시점 = df.iloc[-145]
        _t0_idx = len(_data_frame) - 145

        if _t0_idx < 1:
            raise ValueError(f"{len(_data_frame)} error")

        _net_flow_t0 = _net_flow_all[_t0_idx]
        _net_flow_144 = _net_flow_all[_t0_idx + 1: _t0_idx + 1 + 144]  # 미래 144건

        # ----------------------------
        # 3) 미래 24h 패턴 자료 추가
        # ----------------------------
        _future_feats = self.__build_future_netflow_features_for_online(_net_flow_144)
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] future_feats: {_future_feats}'
        )

        # ----------------------------
        # 4) LightGBM 모델 로드
        # ----------------------------
        # model = lgb.Booster(model_file=MODEL_PATH)

        # ----------------------------
        # 5) Rollout 144 step
        # ----------------------------
        _H_cur = float(_current_rwl)
        _pred_levels = numpy.zeros(144)

        for i in range(144):
            # 현재 NET_FLOW
            if i == 0:
                _net_flow_t = _net_flow_t0
                _net_flow_10m = _net_flow_all[_t0_idx - 1] if _t0_idx - 1 >= 0 else None
                _net_flow_1h = _net_flow_all[_t0_idx - 6] if _t0_idx - 6 >= 0 else None
            else:
                _net_flow_t = _net_flow_144[i - 1]
                _net_flow_10m = _net_flow_144[i - 2] if i - 2 >= 0 else _net_flow_t0
                _net_flow_1h = _net_flow_144[i - 7] if i - 7 >= 0 else _net_flow_t0

            # 피처 생성
            x = self.__build_feature_vector(
                current_level=_H_cur,
                net_flow_t=_net_flow_t,
                net_flow_t_10m=_net_flow_10m,
                net_flow_t_1h=_net_flow_1h,
                future_feats=_future_feats,
            )

            # ΔH 예측
            _flow_future = _net_flow_144[i]

            # 물리 제약
            if abs(_flow_future) <= _FLOW_ZERO_TH:
                _deltaH = 0.0
            else:
                if abs(_flow_future) < _EPS_FLOW:
                    _flow_eff = _EPS_FLOW if _flow_future >= 0 else -_EPS_FLOW
                else:
                    _flow_eff = _flow_future

                ratio_pred = self._model.predict(x.reshape(1, -1))[0]
                _deltaH = ratio_pred * _flow_eff

            # 수위 업데이트
            _H_cur += _deltaH
            _pred_levels[i] = _H_cur

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 예측 완료'
        )

        return _pred_levels[5::6].round(2)

    def __build_future_netflow_features_for_online(self, net_flow_144):
        """10분 간격 144개 NET_FLOW로 미래 24h 패턴 요약."""
        net_flow_144 = numpy.asarray(net_flow_144, float)
        if len(net_flow_144) != 144:
            raise ValueError("net_flow_144 길이는 144이어야 한다.")

        # --- 구간 인덱스 ---
        s0, s6, s12, s18, s24 = 0, 36, 72, 108, 144

        # --- 구간별 누적 ---
        NF_sum_0_6h = net_flow_144[s0:s6].sum().round(3)
        NF_sum_6_12h = net_flow_144[s6:s12].sum().round(3)
        NF_sum_12_18h = net_flow_144[s12:s18].sum().round(3)
        NF_sum_18_24h = net_flow_144[s18:s24].sum().round(3)

        NF_future_sum_0_24h = (
                NF_sum_0_6h + NF_sum_6_12h + NF_sum_12_18h + NF_sum_18_24h
        )
        NF_future_sum_0_24h = NF_future_sum_0_24h.round(3)

        if abs(NF_future_sum_0_24h) < 1e-9:
            NF_front_ratio_0_6h = numpy.array([0.0])
            NF_front_ratio_0_12h = numpy.array([0.0])
        else:
            NF_front_ratio_0_6h = NF_sum_0_6h / NF_future_sum_0_24h
            NF_front_ratio_0_12h = (NF_sum_0_6h + NF_sum_6_12h) / NF_future_sum_0_24h
        NF_front_ratio_0_6h = NF_front_ratio_0_6h.round(3)
        NF_front_ratio_0_12h = NF_front_ratio_0_12h.round(3)
        '''
        # --- 1시간 램프 (6 step) ---
        nf_hourly = net_flow_144.reshape(24, 6).sum(axis=1)
        hour_diff = np.diff(nf_hourly)
    
        NF_ramp1h_max_up   = max(np.max(hour_diff), 0)
        NF_ramp1h_max_down = min(np.min(hour_diff), 0)
        '''
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 파생 항목 생성 완료'
        )

        return {
            "NF_sum_0_6h": NF_sum_0_6h,
            "NF_sum_6_12h": NF_sum_6_12h,
            "NF_sum_12_18h": NF_sum_12_18h,
            "NF_sum_18_24h": NF_sum_18_24h,
            "NF_future_sum_0_24h": NF_future_sum_0_24h,
            "NF_front_ratio_0_6h": NF_front_ratio_0_6h,
            "NF_front_ratio_0_12h": NF_front_ratio_0_12h,
            # "NF_ramp1h_max_up": NF_ramp1h_max_up,
            # "NF_ramp1h_max_down": NF_ramp1h_max_down,
        }

    def __build_feature_vector(self, current_level, net_flow_t, net_flow_t_10m, net_flow_t_1h, future_feats):
        x = numpy.zeros(len(self.FEATURE_COLS), float)

        def setf(name, val):
            x[self.FEATURE_COLS.index(name)] = val

        setf("LW_RWL", current_level)
        setf("NET_FLOW", net_flow_t)

        diff10 = 0.0 if net_flow_t_10m is None else (net_flow_t - net_flow_t_10m)
        diff1h = 0.0 if net_flow_t_1h is None else (net_flow_t - net_flow_t_1h)

        setf("NET_FLOW_DIFF_10m", diff10)
        setf("NET_FLOW_DIFF_1H", diff1h)

        for k, v in future_feats.items():
            if k in self.FEATURE_COLS:
                setf(k, v)

        return x

    def predict(self, param_dict: dict = None) -> list:
        self.logger.info(message=f'param: {param_dict}')
        _dam_cd: str = param_dict.get('dam_cd')
        _from_date: str = param_dict.get('from_date')
        _to_date: str = param_dict.get('to_date')
        _up_edqty: list = param_dict.get('up_edqty')
        _lw_etciqty: list = param_dict.get('lw_etciqty')
        _lw_tdqty: list = param_dict.get('lw_tdqty')
        _init_rwl: list = param_dict.get('init_rwl')
        if (_dam_cd in self.config.get_none_values()
                or _from_date in self.config.get_none_values()
                or _to_date in self.config.get_none_values()
                or not _init_rwl
        ):
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] ' \
                        f'dam_cd: {_dam_cd}, from_date: {_from_date} or to_date: {_to_date} ' \
                        f'or init_rwl: {_init_rwl} is None'
            )
            return []

        _minus_from_date: str = self.__add_time(from_date=_from_date, second_interval=50 * 60, is_add=False)
        _data_dict: dict = self.__create_time_range(from_date=_minus_from_date, to_date=_to_date,
                                                    second_interval=10 * 60)
        _data_dict: dict = self.__bind_param_data(from_date=_from_date, to_date=_to_date, date_dict=_data_dict,
                                                  up_edqty=_up_edqty, lw_etciqty=_lw_etciqty, lw_tdqty=_lw_tdqty)
        _data_frame: pandas.DataFrame = self.__data_preprocessing(data_dict=_data_dict)
        _predict_result: numpy.ndarray = self.__wl_predict(data_frame=_data_frame, init_rwl=_init_rwl)

        if not self._model:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model Is Not Found Error'
            )
            return []

        self.logger.info(message=f'final result: {_predict_result}')
        _result_list: list = [float(_data) for _data in _predict_result]
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 예측 완료'
        )

        del _data_frame

        return _result_list
