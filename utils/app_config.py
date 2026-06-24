import asyncio
import logging
import logging.handlers
import os.path
import sys
from concurrent.futures.thread import ThreadPoolExecutor
from configparser import ConfigParser
from datetime import datetime

import inspect
import schedule
import threading
import time

from clang.cindex import Config

import wlp


class ConfigUtil:
    """ 설정 클래스 """
    _instance = None
    __inited: bool = False
    __executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=3)
    # __semaphore: Semaphore = asyncio.Semaphore(1) # GPU 하나만 접근 허용
    __list_none_value: list = [None, '', 'None', 'NULL']
    __result_column: list = ['Tagname', 'Timestamp', 'Value', 'Quality']
    __config_options: dict = {
        'CONFIG': {
            'PORT': 5000,
            'BIT': None,
            'LOG_PATH': '_logs',
            'LOG_NAME': 'wlp'
        },
        'HISTORIAN': {
            'IP': None,
            'USER': None,
            'PASSWORD': None,
            'LOCAL_TIME': '-9',
            'TIME_FORMAT': '%Y-%m-%d %H:%M:%S',
            'TIME_FORMAT_ENG': '%m/%d/%Y %I:%M:%S %p'
        },
        'DATABASE': {
            'DSN': None,
            'DRIVER': None,
            'IP': None,
            'PORT': None,
            'DATABASE': None,
            'USER': None,
            'PASSWORD': None,
            'MAX_CONNECTION': 1,
            'MIN_CACHE': 1,
            'MAX_CACHE': 1,
            'MAX_SHARE': 1
        },
        'MODEL': {
            'TAG_NAMES': [
                ["in36_out36_off1", 36, 36, 1],
                ["in72_out36_off37", 72, 36, 37],
                ["in108_out36_off73", 108, 36, 73],
                ["in144_out36_off109", 144, 36, 109]
            ],
            'SUFFIX': 'time_series_forecast_model_144.h5',
            'PATH': '_models',
            'TIME_ZONE': 'Asia/Seoul',
            'HIGH_FLAG_VALUE': 80,
            'KEY_NAME': [
                'dam_cd', 'from_date', 'to_date',
                'up_edqty', 'up_tdqty', 'use_co_qy',
                'last_rwl'
            ],
            'MIN_MAX': {
                'UP_TDQTY': [0.0, 3511.839],
                'LW_TDQTY': [0.0, 3884.008],
                'LW_RWL': [25.155, 30.84],
                'LW_RWL_DELTA': [-2.805, 2.7817]
            },
            'RELOADABLE': 'TRUE',
            'RELOAD_TIME': '00:00'
        }
    }

    def __new__(cls, *args, **kwargs) -> _instance:
        """ 생성 """
        if cls._instance is None:
            cls._instance = super(ConfigUtil, cls).__new__(cls)
        return cls._instance

    def __init__(self, config_file_name: str = None) -> None:
        """ 초기화 """
        if not self.__inited:
            self.__class__.__inited = True
            if config_file_name in self.__list_none_value:
                _root_path: str = self.get_root_directory()
                config_file_name = os.path.join(_root_path, 'config.ini')
            self.__parse_config(config_file_name=config_file_name)

    def get_none_values(self) -> list:
        """ None Value 리스트 """
        return self.__list_none_value

    def get_result_column(self) -> list:
        """ Historian 컬럼 목록 """
        return self.__result_column

    def __parse_config(self, config_file_name: str) -> None:
        """ config 파일에서 데이터를 불러와 dict에 저장
            Args:
                config_file_name (str): config 파일명
        """
        if config_file_name in self.__list_none_value:
            return

        self.__configs = ConfigParser()
        if not self.__configs.read(config_file_name):
            LogUtil().error(
                message=f'{self.__module__}.{self.__class__.__name__}.parse_config Error: Config File Not Exist'
            )
            sys.exit(1)

        for _key in self.__config_options.keys():
            if not self.__configs.has_section(_key):
                continue
            for _value in self.__config_options[_key].keys():
                if not self.__configs.has_option(_key, _value):
                    continue
                self.__config_options[_key][_value] = self.__configs.get(_key, _value)

    def get_configs(self) -> dict:
        """ config dict를 불러옴
            Returns:
                self.__config_options (dict): config dict
        """
        return self.__config_options

    def get_resource_directory(self) -> str:
        """ 프로젝트 ROOT Directory 경로 불러옴 """
        if getattr(sys, 'frozen', False):
            """ exe """
            return sys._MEIPASS if hasattr(sys, '_MEIPASS') else os.path.dirname(sys.executable)
        else:
            """ 인터프리터 """
            return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def get_root_directory(self) -> str:
        """ 프로젝트 ROOT Directory 경로 불러옴 """
        if getattr(sys, 'frozen', False):
            """ exe """
            return os.path.dirname(sys.executable)
        else:
            """ 인터프리터 """
            return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def change_function_name(self, function_name: str) -> str:
        """ 로거용 함수명으로 변경 """
        return function_name.strip("_")

    def get_executor(self) -> ThreadPoolExecutor:
        return self.__executor


class LogUtil:
    """ 로그관련 클래스 """
    _instance = None
    __inited: bool = False
    __logger: logging.Logger = None

    def __new__(cls, *args, **kwargs) -> _instance:
        """ 생성 """
        if cls._instance is None:
            cls._instance = super(LogUtil, cls).__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """ 초기화 """
        if not self.__inited:
            self.__class__.__inited = True
            self.__logger = logging.getLogger(name=__name__)
            _log_format: str = '[%(asctime)s-%(levelname)s] >> %(message)s'
            _log_formatter: logging.Formatter = logging.Formatter(fmt=_log_format)
            _file_max_bytes: int = 100 * 1024 * 1024
            _file_name_prefix: str = datetime.now().strftime('%y%m%d')
            _config_config: dict = ConfigUtil().get_configs().get('CONFIG', {})
            _log_path: str = _config_config.get('LOG_PATH')
            _root_path: str = ConfigUtil().get_root_directory()
            _log_path: str = os.path.join(_root_path, _log_path)

            if not os.path.exists(_log_path):
                os.makedirs(_log_path)
            _file_name = os.path.join(_log_path, f'{_config_config.get('LOG_NAME')}.log')

            _log_file_handler: logging.handlers.TimedRotatingFileHandler = logging.handlers.TimedRotatingFileHandler(
                filename=f'./{_file_name}',
                when='midnight',
                interval=1,
                backupCount=20,
                encoding='utf-8'
            )
            _log_file_handler.prefix = _file_name_prefix
            _log_file_handler.setFormatter(fmt=_log_formatter)

            self.__logger.propagate = False
            self.__logger.setLevel(level=logging.INFO)
            self.__logger.addHandler(hdlr=_log_file_handler)

    def get_logger(self) -> logging.Logger:
        """ 로거 가져오기
            Returns:
                self.__logger (logging.Logger): 로거
        """
        return self.__logger

    def info(self, message: str) -> None:
        """ 인포로그 기록
            Args:
                message (str): 표시할 메세지
        """
        self.__logger.log(level=logging.INFO, msg=message)

    def error(self, message: str) -> None:
        """ 에러로그 기록
            Args:
                message (str): 표시할 메세지
        """
        self.__logger.log(level=logging.ERROR, msg=message)


class Scheduler:
    _instance = None
    __inited: bool = False
    is_running: bool = False
    __scheduler_thread = None
    __logger: LogUtil = None
    __config_util: ConfigUtil = None
    __reloadable: str = ''
    __reload_time: str = ''

    def __new__(cls, *args, **kwargs) -> _instance:
        """ 생성 """
        if cls._instance is None:
            cls._instance = super(Scheduler, cls).__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """ 초기화 """
        if not self.__inited:
            self.__class__.__inited = True
            self.__logger: LogUtil = LogUtil()
            self.__config_util: ConfigUtil = ConfigUtil()
            self.__singleton_reset_schedule()
            _config_model: dict = self.__config_util.get_configs().get('MODEL', {})
            self.__reloadable = _config_model.get('RELOADABLE')
            self.__reload_time = _config_model.get('RELOAD_TIME')

    def __singleton_reset_schedule(self):
        schedule.every().day.at(self.__reload_time).do(self.__singleton_reset_job)

    def __singleton_reset_job(self):
        wlp.WLP.reset_instance()

    def __run_pending(self):
        self.is_running = True
        while self.is_running:
            try:
                schedule.run_pending()
            except Exception as e:
                self.__logger.error(
                    message=f'[{self.__module__}.{self.__class__.__name__}.{self.__config_util.change_function_name(inspect.currentframe().f_code.co_name)}] Run Pending Error: {e}'
                )
            time.sleep(1)

    def start(self):
        if self.__reloadable.lower() == 'true' and (self.__scheduler_thread is None or not self.__scheduler_thread.is_alive()):
            self.__scheduler_thread = threading.Thread(target=self.__run_pending, daemon=True)
            self.__scheduler_thread.start()
        else:
            self.__logger.info(
                message=f'[{self.__module__}.{self.__class__.__name__}.start] Scheduler Already Working'
            )

    def stop(self):
        self.is_running = False
        if self.__scheduler_thread and self.__scheduler_thread.is_alive():
            self.__scheduler_thread.join(timeout=2)
            self.__logger.info(
                message=f'[{self.__module__}.{self.__class__.__name__}.stop] Scheduler Stop'
            )
