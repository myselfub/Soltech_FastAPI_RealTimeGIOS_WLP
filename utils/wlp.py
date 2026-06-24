import calendar
import datetime
import inspect
import json
import math
import os

import numpy
import pandas
import tensorflow
from tensorflow.keras import layers, constraints, models, optimizers, losses

from utils import app_config


class WLP:
    """ 저수위예측 """
    _instance = None
    __inited: bool = False
    _model: tensorflow.keras.Model or None = None
    logger: app_config.LogUtil or None = None
    config: app_config.ConfigUtil or None = None

    FEATURES = [
        "UP_EDQTY", "UP_EDQTY_lag1h", "LW_EDQTY", "LW_TDQTY", "NET_FLOW",
        "Y_sin", "Y_cos", "Q_cos",
        "Q_sin", "D_sin", "D_cos"
    ]
    WIN = 144
    K_UP, K_SF = 6, 4
    LR = 3e-4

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
        :param model_file_list: 모델 파일명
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
            try:
                def build_model(win: int = self.WIN, n_feats: int = len(self.FEATURES)) -> tensorflow.keras.Model:
                    """
                    v2 구조 (개선판):
                      inp_main -> [abs_flow(4ch), net_flow(1ch), time_enc(6ch)]
                      abs_flow → FIR_Positive (유입+, 방류-)
                      net_flow → FIR_Positive + scale
                      time_enc → TE_conv1/2
                      output = baseline(stopgrad) + head
                    """
                    inp_main = layers.Input(shape=(win, n_feats), name="inp_main")
                    inp_base = layers.Input(shape=(win, 1), name="inp_base")

                    abs_flow = layers.Lambda(lambda t: t[:, :, 0:4], name="abs_flow")(inp_main)
                    net_flow = layers.Lambda(lambda t: t[:, :, 4:5], name="net_flow")(inp_main)
                    time_enc = layers.Lambda(lambda t: t[:, :, 5:], name="time_enc")(inp_main)

                    # 절대량 분해
                    up_now = layers.Lambda(lambda t: t[:, :, 0:1], name="up_now")(abs_flow)  # UP_EDQTY
                    up_lag1h = layers.Lambda(lambda t: t[:, :, 1:2], name="up_lag1h")(abs_flow)  # UP_EDQTY_lag1h
                    self_ed = layers.Lambda(lambda t: t[:, :, 2:3], name="self_ed")(abs_flow)  # LW_EDQTY
                    self_td = layers.Lambda(lambda t: t[:, :, 3:4], name="self_td")(abs_flow)  # LW_TDQTY

                    up_now_fir = FIR_Positive(kernel_size=self.K_UP, name="FIR_up_now_pos")(up_now)
                    up_lag_fir = FIR_Positive(kernel_size=self.K_UP, name="FIR_up_lag_pos")(up_lag1h)

                    self_ed_neg = layers.Lambda(lambda t: -t, name="self_ed_neg")(self_ed)
                    self_td_neg = layers.Lambda(lambda t: -t, name="self_td_neg")(self_td)
                    self_ed_fir = FIR_Positive(kernel_size=self.K_SF, name="FIR_self_ed_neg")(self_ed_neg)
                    self_td_fir = FIR_Positive(kernel_size=self.K_SF, name="FIR_self_td_neg")(self_td_neg)

                    # 순유입 FIR
                    net_flow_fir = FIR_Positive(kernel_size=self.K_UP, name="FIR_netflow_pos")(net_flow)

                    # 순유입 게인 축소 (고주파 과민 반응 억제)
                    scale_net = layers.Lambda(lambda t: 0.3 * t, name="scale_netflow")(net_flow_fir)

                    # 시간 인코딩 branch
                    te_fir = layers.Conv1D(4, 5, padding="causal", activation="relu", name="TE_conv1")(time_enc)
                    te_fir = layers.Conv1D(1, 3, padding="causal", activation=None, name="TE_conv2")(te_fir)

                    # driver 합성
                    h_lin = layers.Add(name="driver_sum")([
                        up_now_fir,
                        up_lag_fir,
                        self_ed_fir,
                        self_td_fir,
                        scale_net,
                        te_fir,
                    ])

                    # residual refinement
                    res = layers.Conv1D(8, 3, padding="causal", activation="relu", name="res1")(h_lin)
                    res = layers.Conv1D(1, 3, padding="causal", activation=None, name="res2")(res)
                    h = layers.Add(name="driver_plus_res")([h_lin, res])

                    head = layers.Conv1D(1, 1, padding="valid", activation=None, name="head")(h)

                    # baseline은 gradient 차단 후 단순 더하기
                    base_sg = layers.Lambda(lambda z: tensorflow.stop_gradient(z), name="base_stopgrad")(inp_base)
                    out = layers.Add(name="y_with_baseline")([head, base_sg])

                    model = models.Model([inp_main, inp_base], out, name="HydroSysID_SameWindow_MinMax_v2")
                    model.compile(
                        optimizer=optimizers.Adam(self.LR),
                        loss=losses.Huber(delta=1.0),
                        metrics=["mae"]
                    )
                    return model

                class FIR_Positive(layers.Layer):
                    """Conv1D with NonNeg kernel constraint, causal."""

                    def __init__(self, kernel_size: int, **kwargs):
                        super().__init__(**kwargs)
                        self.kernel_size = int(kernel_size)
                        self.conv = layers.Conv1D(
                            filters=1,
                            kernel_size=self.kernel_size,
                            padding="causal",
                            use_bias=True,
                            kernel_constraint=constraints.NonNeg(),
                        )

                    def call(self, x):
                        return self.conv(x)

                    def get_config(self):
                        cfg = super().get_config()
                        cfg.update({"kernel_size": self.kernel_size})
                        return cfg

                """
                    1) InstantResponse 아키텍처를 빌드
                    2) 더미 입력으로 한 번 forward → 변수 초기화
                    3) .load_weights()
                """
                __model: tensorflow.keras.Model = build_model()
                _ = __model.predict(
                    [
                        numpy.zeros((1, self.WIN, len(self.FEATURES)), dtype=numpy.float32),
                        numpy.zeros((1, self.WIN, 1), dtype=numpy.float32)
                    ],
                    verbose=0
                )

                __model.load_weights(_model_file)
                __model.summary()
                self._model: tensorflow.keras.Model = __model

            except Exception as e:
                self.logger.error(
                    message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Load Model Error: {_model_file}, {e}'
                )
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model 초기화 완료'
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
                          up_edqty: list = None, lw_edqty: list = None, lw_tdqty: list = None) -> dict:

        if from_date in self.config.get_none_values() or to_date in self.config.get_none_values():
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] from_date or to_date is None'
            )
            return {}

        lw_edqty.insert(0, None)
        lw_tdqty.insert(0, None)
        _date_dict: dict = self.__create_time_range(from_date=from_date, to_date=to_date, second_interval=60 * 60)
        _date_list: list = list(_date_dict.keys())

        _data_result_dict: dict = {}
        for _index, _date_key in enumerate(_date_list):
            _data_result_dict[_date_key] = {
                'UP_EDQTY': up_edqty[_index] if len(up_edqty) > _index else None,
                'LW_EDQTY': lw_edqty[_index] if len(lw_edqty) > _index else None,
                'LW_TDQTY': lw_tdqty[_index] if len(lw_tdqty) > _index else None
            }

        for _date_key in _data_result_dict:
            date_dict[_date_key].update(_data_result_dict[_date_key])

        return date_dict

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
        """ 앞 뒤 차이값 구하기 (Deprecated)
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

        _keys: list = list(data_dict.keys())
        _date_result: list = []
        _time_result: list = []
        _quarter_result: list = []

        _up_edqty_result: list = []
        _lw_edqty_result: list = []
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
            _lw_edqty_result.append(_value.get('LW_EDQTY'))
            _lw_tdqty_result.append(_value.get('LW_TDQTY'))

        _up_edqty_result: list = [None, None, None, None, None, None] + _up_edqty_result

        _up_edqty_result: list = pandas.Series(pandas.Series(_up_edqty_result).bfill().tolist()).ffill().tolist()
        _lw_edqty_result: list = pandas.Series(pandas.Series(_lw_edqty_result).bfill().tolist()).ffill().tolist()
        _lw_tdqty_result: list = pandas.Series(pandas.Series(_lw_tdqty_result).bfill().tolist()).ffill().tolist()

        _up_edqty_result_lag1h: list = _up_edqty_result[:-6]
        _up_edqty_result: list = _up_edqty_result[6:]

        _data_frame: pandas.DataFrame = pandas.DataFrame({
            'Timestamp': _keys,
            'UP_EDQTY': numpy.array(_up_edqty_result, dtype=numpy.float32),
            'UP_EDQTY_lag1h': numpy.array(_up_edqty_result_lag1h, dtype=numpy.float32),
            'LW_EDQTY': numpy.array(_lw_edqty_result, dtype=numpy.float32),
            'LW_TDQTY': numpy.array(_lw_tdqty_result, dtype=numpy.float32),
            'Y_sin': numpy.array([_date[0] for _date in _date_result], dtype=numpy.float32),
            'Y_cos': numpy.array([_date[1] for _date in _date_result], dtype=numpy.float32),
            'D_sin': numpy.array([_time[0] for _time in _time_result], dtype=numpy.int8),
            'D_cos': numpy.array([_time[1] for _time in _time_result], dtype=numpy.int8),
            'Q_sin': numpy.array([_quarter[0] for _quarter in _quarter_result], dtype=numpy.float32),
            'Q_cos': numpy.array([_quarter[1] for _quarter in _quarter_result], dtype=numpy.float32)
        })
        _data_frame.drop(_data_frame.index[0], inplace=True)
        # 총방류량을 비발전 방류량으로 변환
        _data_frame["LW_TDQTY"] = (_data_frame["LW_TDQTY"] - _data_frame["LW_EDQTY"]).clip(lower=0.0)

        # NET_FLOW = UP_EDQTY_lag1h - LW_TDQTY
        _data_frame["NET_FLOW"] = _data_frame["UP_EDQTY_lag1h"] - _data_frame["LW_TDQTY"]

        __root_path: str = app_config.ConfigUtil().get_root_directory()
        #__csv_path: str = os.path.join(__root_path, 'cyclic_features.csv')
        #_data_frame.to_csv(__csv_path, index=False, encoding="utf-8-sig")

        _data_frame.drop(columns='Timestamp', inplace=True)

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
        # return numpy.clip((numpy.clip(values, min_value, max_value) - min_value) / (max_value - min_value), 0, 1, dtype=numpy.float32)
        return numpy.clip((values - min_value) / (max_value - min_value), 0, 1,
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
        return numpy.round(values * (max_value - min_value) + min_value, decimals=2)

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
            if _key in _data_frame.columns:
                _data_frame[_key] = self.__minmax_n11n_safety_clac(values=_data_frame.get(_key).to_numpy(float),
                                                                   min_value=_min_value,
                                                                   max_value=_max_value)

        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 정규화 완료'
        )

        return _data_frame

    def build_single_window(self, df_norm, baseline_norm) -> tuple:  # baseline (정규화된 수위)
        # if len(df_norm) < WIN + 1:
        #     raise ValueError(f"필요한 행 수는 최소 {WIN+1}행입니다. (현재 {len(df_norm)}행)")

        # 입력 X: 1~144행
        X_win = df_norm[self.FEATURES].iloc[:self.WIN].to_numpy(dtype=numpy.float32)  # (WIN, F)

        # baseline 윈도우 (WIN 길이만큼 복제)
        B_win = numpy.full((self.WIN, 1), baseline_norm, dtype=numpy.float32)

        # 배치 차원 추가 → (1, WIN, F), (1, WIN, 1)
        X_win = X_win[None, :, :]
        B_win = B_win[None, :, :]
        return X_win, B_win

    def clip_first_hour_step(self, pred_val, in_rwl, k_up, k_down) -> float:
        init_val = in_rwl[-1]  # 수위 초기값
        prev_val = in_rwl[0]  # 그 직전 수위
        dh = init_val - prev_val  # 최근 10분 변화량

        upper_bound = init_val + k_up * abs(dh)
        lower_bound = init_val - k_down * abs(dh)

        ret = pred_val
        if pred_val > upper_bound:
            ret = upper_bound
        elif pred_val < lower_bound:
            ret = lower_bound

        return round(ret, 2)

    def predict(self, param_dict: dict = None) -> list:
        self.logger.info(message=f'param: {param_dict}')
        _dam_cd: str = param_dict.get('dam_cd')
        _from_date: str = param_dict.get('from_date')
        _to_date: str = param_dict.get('to_date')
        _up_edqty: list = param_dict.get('up_edqty')
        _lw_edqty: list = param_dict.get('lw_edqty')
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

        _data_dict: dict = self.__create_time_range(from_date=_from_date, to_date=_to_date, second_interval=10 * 60)
        _data_dict: dict = self.__bind_param_data(from_date=_from_date, to_date=_to_date, date_dict=_data_dict,
                                                  up_edqty=_up_edqty, lw_edqty=_lw_edqty, lw_tdqty=_lw_tdqty)
        _data_frame: pandas.DataFrame = self.__data_preprocessing(data_dict=_data_dict)
        _data_frame: pandas.DataFrame = self.__data_n11n(data_frame=_data_frame)

        _config_model: dict = self.config.get_configs().get('MODEL', {})
        _min_max_dict: dict = json.loads(_config_model.get('MIN_MAX'))
        _init_rwl_min_value: float = float(_min_max_dict.get('LW_RWL')[0])
        _init_rwl_max_value: float = float(_min_max_dict.get('LW_RWL')[1])
        _rwl_n11n_data: float = 0
        if _init_rwl_max_value > _init_rwl_min_value:
            _rwl_n11n_data: float = (float(_init_rwl[-1]) - _init_rwl_min_value) / (_init_rwl_max_value - _init_rwl_min_value)

        if not self._model:
            self.logger.error(
                message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] Model Is Not Found Error: {tag}.{_suffix}'
            )
            return []

        X_win, B_win = self.build_single_window(_data_frame, _rwl_n11n_data)

        _output_n11n_data = self._model.predict([X_win, B_win], batch_size=256, verbose=0).squeeze(-1)

        _predict_den11n_data = self.__minmax_den11n_safety_clac(values=_output_n11n_data,
                                                                min_value=_init_rwl_min_value,
                                                                max_value=_init_rwl_max_value)
        self.logger.info(message=f'inv norm: {_predict_den11n_data}')

        _predict_result: list = list()
        _predict_result.extend(_predict_den11n_data[0][5::6])
        self.logger.info(message=f'hour step sampling: {_predict_result}')

        # Postprocessing
        first_val = _predict_result[0]
        _predict_result[0] = self.clip_first_hour_step(first_val, _init_rwl, k_up=0.2, k_down=0.2)
        self.logger.info(message=f'final result: {_predict_result}')
        _predict_result = [float(_data) for _data in _predict_result]
        """
        _data_frame_list: list[numpy.ndarray] = [_data_frame.iloc[:].to_numpy()]
        _input_ndarray: numpy.ndarray = numpy.asarray(_data_frame_list, numpy.float32)
        _output_data: numpy.ndarray = self._model.predict(_input_ndarray, batch_size=64, verbose=0)
        _output_n11n_data: numpy.ndarray = numpy.clip(_output_data, 0, 1)
        _predict_den11n_data = self.__minmax_den11n_safety_clac(values=_output_n11n_data,
                                                                min_value=_init_rwl_min_value,
                                                                max_value=_init_rwl_max_value)
        _predict_result.extend(_predict_den11n_data[0][5::6])

        _predict_result = [float(_data) for _data in _predict_result]
        """
        self.logger.info(
            message=f'[{self.__module__}.{self.__class__.__name__}.{self.config.change_function_name(inspect.currentframe().f_code.co_name)}] 예측 완료'
        )

        return _predict_result
