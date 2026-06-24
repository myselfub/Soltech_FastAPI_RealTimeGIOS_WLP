import asyncio
import logging
import logging.handlers
import os.path
import sys
from concurrent.futures.thread import ThreadPoolExecutor
from configparser import ConfigParser
from datetime import datetime

import inspect
import threading
import time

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
        'MODEL': {
            'FILE_NAME': 'best_samewin_v2.weights.h5',
            'PATH': '_models',
            'TIME_ZONE': 'Asia/Seoul',
            'MIN_MAX': {
                'UP_EDQTY': [0.0, 281.922],
                'UP_EDQTY_lag1h': [0.0, 281.922],
                'LW_EDQTY': [0.0, 59.722],
                'LW_TDQTY': [25.155, 3872.176],
                'NET_FLOW': [-3638.2039999999997, 223.669],
                'LW_RWL': [25.155, 30.84]
            },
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
