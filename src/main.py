import numpy as np
import os
import collections
from os.path import dirname, abspath
from copy import deepcopy
from sacred import Experiment, SETTINGS
from sacred.observers import FileStorageObserver
from sacred.utils import apply_backspaces_and_linefeeds
import sys
import torch as th
from utils.logging import get_logger
import yaml
import traceback
import sacred.utils

# 解决 Windows 下的 Sacred 堆栈过滤崩溃问题
sacred.utils.print_filtered_stacktrace = traceback.print_exc

from run import run

# 设置文件路径
_current_dir = os.path.dirname(os.path.abspath(__file__))

# 核心：物理隔离环境路径注入
sys.path.insert(0, os.path.abspath(os.path.join(_current_dir, "envs_src")))
sys.path.insert(0, os.path.abspath(os.path.join(_current_dir, "envs_src/mpe")))
sys.path.insert(0, os.path.abspath(os.path.join(_current_dir, "envs_src/lbforaging")))

# 基础框架配置
os.environ["SC2PATH"] = '~/pymarl/3rdparty/StarCraftII/'
SETTINGS['CAPTURE_MODE'] = "no" # Windows 环境必须设置为 "no"
logger = get_logger()

ex = Experiment("pymarl")
ex.logger = logger
ex.captured_out_filter = apply_backspaces_and_linefeeds

results_path = os.path.join(dirname(dirname(abspath(__file__))), "results")

@ex.main
def main(_run, _config, _log):
    # 构建配置副本并初始化随机种子
    config = config_copy(_config)
    np.random.seed(config["seed"])
    th.manual_seed(config["seed"])
    config['env_args']['seed'] = config["seed"]

    # 启动训练流程
    run(_run, config, _log)

def _get_config(params, arg_name, subfolder):
    config_name = None
    # 兼容 --env-config 和 --env_config
    possible_args = [arg_name, arg_name.replace("-", "_")]
    
    # 查找并提取配置文件名
    for _i, _v in enumerate(params):
        if _v.split("=")[0] in possible_args:
            config_name = _v.split("=")[1]
            del params[_i]
            break

    if config_name is not None:
        path = os.path.join(os.path.dirname(__file__), "config", subfolder, f"{config_name}.yaml")
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到配置文件: {path}")
        with open(path, "r") as f:
            try:
                # 使用安全加载，消除 DeprecationWarning
                config_dict = yaml.safe_load(f)
            except yaml.YAMLError as exc:
                assert False, f"{config_name}.yaml error: {exc}"
        return config_dict
    return {} # 找不到则返回空字典，防止 NoneType 崩溃

def recursive_dict_update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

def config_copy(config):
    if isinstance(config, dict):
        return {k: config_copy(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [config_copy(v) for v in config]
    else:
        return deepcopy(config)

if __name__ == '__main__':
    params = deepcopy(sys.argv)

    # 1. 加载默认配置
    with open(os.path.join(os.path.dirname(__file__), "config", "default.yaml"), "r") as f:
        config_dict = yaml.safe_load(f)

    # 2. 依次加载环境配置和算法配置项
    # 先处理环境参数，后处理算法参数
    env_config = _get_config(params, "--env-config", "envs")
    alg_config = _get_config(params, "--config", "algs")
    
    # 3. 递归合并配置字典，解决 NoneType 报错
    config_dict = recursive_dict_update(config_dict, env_config)
    config_dict = recursive_dict_update(config_dict, alg_config)

    # 4. 注册到 Sacred
    ex.add_config(config_dict)

    # 5. 设置文件观察者（保存实验结果）
    logger.info("Initializing FileStorageObserver in results/sacred")
    file_obs_path = os.path.join(results_path, "sacred")
    ex.observers.append(FileStorageObserver.create(file_obs_path))

    # 6. 正式启动 Sacred 命令解析
    ex.run_commandline(params)
