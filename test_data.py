from utils import communication


def test():
    lw_rwl_list = [28.537, 28.505, 28.495, 28.4867, 28.46, 28.46, 28.43, 28.43, 28.4067, 28.39, 28.3867, 28.354,
                   28.357, 28.3257, 28.32, 28.306, 28.282, 28.28, 28.255, 28.248, 28.23, 28.213, 28.21, 28.19, 28.185,
                   28.1643, 28.148, 28.14, 28.12, 28.116, 28.0957, 28.08, 28.07, 28.053, 28.048, 28.03, 28.02, 28.01,
                   27.991,
                   27.987, 27.97, 27.95, 27.94, 27.92, 27.91, 27.89, 27.88, 27.87, 27.85, 27.838, 27.82, 27.803, 27.795,
                   27.775, 27.761, 27.8788, 27.9186, 27.9514, 28.0525, 28.082, 28.1483, 28.216, 28.2614, 28.33, 28.3814,
                   28.4443, 28.5, 28.4088, 28.4443, 28.4188, 28.39, 28.41, 28.3517, 28.38, 28.3314, 28.3167, 28.3183,
                   28.278,
                   28.293, 28.26, 28.25, 28.236, 28.208, 28.21, 28.1833, 28.174, 28.1567, 28.134, 28.13, 28.1, 28.1,
                   28.0867,
                   28.063, 28.065, 28.04, 28.03, 28.0167, 27.99, 27.99, 27.965, 27.959, 27.946, 27.921, 27.917, 27.89,
                   27.88,
                   27.8657, 27.845, 27.838, 27.82, 27.807, 27.8, 27.774, 27.768, 27.75, 27.8663, 27.9086, 27.9433,
                   28.04,
                   28.07, 28.1414, 28.2, 28.255, 28.3229, 28.3671, 28.4343, 28.49, 28.5438, 28.605, 28.6517, 28.7157,
                   28.6213, 28.6643, 28.6317, 28.6057, 28.6229, 28.562, 28.5929, 28.5433, 28.5471, 28.54, 28.502,
                   28.514,
                   28.468]
    lw_tdqty_list = [23.198, 23.228, 23.472, 23.458, 23.416, 23.433, 23.397, 23.384, 23.359, 23.321, 23.331, 23.309,
                     23.781,
                     24.065, 24.047, 24.031, 24.021, 24.01, 23.812, 23.621, 23.616, 23.595, 23.581, 23.543, 23.024,
                     22.218,
                     22.213, 22.209, 22.184, 22.162, 21.779, 21.226, 21.213, 21.197, 21.188, 21.179, 21.16, 21.133,
                     21.114,
                     21.083, 21.076, 21.093, 20.652, 20.999, 21.004, 20.977, 20.964, 20.94, 21.397, 22.037, 22.023,
                     22.013,
                     22.015, 21.98, 21.928, 22.038, 22.085, 22.137, 22.236, 22.283, 22.409, 22.494, 22.567, 22.63,
                     22.68,
                     22.742, 22.848, 22.769, 22.822, 22.811, 22.749, 22.789, 22.814, 22.939, 22.884, 22.883, 22.86,
                     22.803,
                     23.461, 24.023, 24.041, 24.009, 24.008, 24.012, 23.957, 23.939, 23.911, 23.896, 23.881, 23.851,
                     23.164,
                     22.683, 22.671, 22.66, 22.633, 22.63, 22.458, 22.218, 22.195, 22.178, 22.176, 22.132, 22.105,
                     22.075,
                     22.066, 22.077, 22.045, 22.017, 21.983, 21.958, 21.939, 21.918, 21.895, 21.864, 21.832, 21.816,
                     21.816,
                     21.944, 22.171, 22.205, 22.322, 22.394, 22.44, 22.531, 22.595, 22.672, 22.817, 22.884, 22.984,
                     23.015,
                     23.092, 23.053, 23.641, 23.658, 23.618, 23.65, 23.589, 23.631, 23.563, 23.435, 23.384, 23.383,
                     23.411,
                     23.321]
    up_tdqty_list = [11.759, 11.747, 11.73, 11.753, 11.761, 11.689, 10.945, 10.947, 10.938, 10.969, 10.989, 10.963,
                     10.903,
                     10.848, 10.867, 10.893, 10.887, 10.839, 10.593, 10.616, 10.67, 10.672, 10.566, 10.617, 10.957,
                     10.934,
                     10.914, 10.943, 10.964, 10.938, 10.688, 10.676, 10.68, 10.679, 10.693, 10.724, 10.96, 10.972,
                     10.977,
                     10.935, 10.92, 11.031, 11.159, 11.165, 11.164, 11.158, 11.165, 11.197, 11.465, 11.465, 11.465,
                     11.466,
                     11.491, 11.527, 112.179, 122.072, 122.462, 122.77, 122.725, 122.76, 122.813, 122.872, 123.154,
                     123.19,
                     123.176, 117.03, 11.532, 11.536, 11.549, 11.524, 11.552, 11.566, 11.801, 11.764, 11.76, 11.758,
                     11.782,
                     11.762, 11.493, 11.49, 11.486, 11.471, 11.481, 11.468, 11.452, 11.445, 11.443, 11.382, 11.356,
                     11.296,
                     11.054, 11.096, 11.098, 11.102, 11.12, 11.066, 10.88, 10.904, 10.909, 10.881, 10.919, 10.878,
                     10.652,
                     10.679, 10.644, 10.647, 10.625, 10.651, 10.916, 10.898, 10.907, 10.934, 10.966, 10.923, 10.668,
                     10.66,
                     10.639, 65.84, 121.242, 121.506, 121.914, 121.611, 122.114, 122.236, 122.328, 122.501, 122.832,
                     122.928,
                     123.042, 119.211, 11.26, 11.293, 11.548, 11.557, 11.533, 11.486, 11.536, 11.505, 11.473, 11.453,
                     11.434,
                     11.442, 11.447, 11.431]
    import datetime

    _datetime_format: str = '%Y-%m-%d %H:%M:%S'
    _from_datetime: datetime.datetime = datetime.datetime.strptime('2025-01-01 00:10:00', _datetime_format)
    _to_datetime: datetime.datetime = datetime.datetime.strptime('2025-01-02 00:00:00', _datetime_format)
    _delta = datetime.timedelta(seconds=600)

    _date_list: list = []
    _current_datetime: datetime.datetime = _from_datetime
    while _current_datetime <= _to_datetime:
        _key: str = _current_datetime.strftime(_datetime_format)
        _date_list.append({'datetime': _key})
        _current_datetime += _delta

    for _idx, _dict in enumerate(_date_list):
        _dict['lw_rwl'] = lw_rwl_list[_idx]
        _dict['lw_tdqty'] = lw_tdqty_list[_idx]
        _dict['up_tdqty'] = up_tdqty_list[_idx]

    _date_list.insert(0, {'datetime': '2025-01-01 00:00:00', 'lw_rwl': 28.516, 'lw_tdqty': 23.17, 'up_tdqty': 11.751})

    return _date_list


def database_init(max_connection: int = None, min_cache: int = None, max_cache: int = None,
                  max_share: int = None, blocking: bool = None, dsn: str = None,
                  ip: str = None, port: str = None, database: str = None, user: str = None,
                  password: str = None) -> None:
    """ Database 연결
        :return None
    """
    from utils import app_config
    config = app_config.ConfigUtil()
    if (ip in config.get_none_values()
            or user in config.get_none_values()):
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
        _database = communication.Database(max_connection, min_cache, max_cache, max_share, blocking, dsn, ip,
                                           port, database, user, password)
        return _database
    except Exception as e:
        print(e)


def data_insert():
    _database = database_init()
    _list = test()
    print(_list)
    for _dict in _list:
        _database.insert(
            f"INSERT INTO [DBSCHEMA].TEST (DATETIME, LW_TDQTY, UP_TDQTY, LW_RWL) VALUES ('{_dict.get('datetime')}', '{_dict.get('lw_tdqty')}', '{_dict.get('up_tdqty')}', '{_dict.get('lw_rwl')}');")


if __name__ == '__main__':
    data_insert()
