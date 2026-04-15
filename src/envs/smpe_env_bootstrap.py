import sys
import warnings
from pathlib import Path

from gym.envs.registration import register


_ENV_SRC_DIR = Path(__file__).resolve().parent.parent / "envs_src"


def bootstrap_smpe_envs():
    _ensure_env_source_paths()
    _import_local_lbforaging()
    _import_external_rware()
    _register_smpe_lbf_envs()


def _ensure_env_source_paths():
    path_strings = [
        str(_ENV_SRC_DIR),
        str(_ENV_SRC_DIR / "mpe"),
        str(_ENV_SRC_DIR / "lbforaging"),
    ]
    for path in reversed(path_strings):
        if path not in sys.path:
            sys.path.insert(0, path)

def _register_smpe_lbf_envs():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Overriding environment.*",
            category=UserWarning,
        )
        for env_id, kwargs in _SMPE_LBF_ENV_SPECS:
            register(
                id=env_id,
                entry_point="lbforaging.foraging:ForagingEnv",
                kwargs=kwargs,
            )


def _import_local_lbforaging():
    try:
        import lbforaging  # noqa: F401
    except ModuleNotFoundError:
        pass


def _import_external_rware():
    try:
        import rware  # noqa: F401
    except ModuleNotFoundError:
        pass


_SMPE_LBF_ENV_SPECS = [
    (
        "Foraging-8x8-5p-1f-coop-v2",
        {
            "players": 5,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 1,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-11x11-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 2,
            "sight": 11,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-15x15-3p-4f-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (15, 15),
            "max_food": 4,
            "sight": 15,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-15x15-3p-4f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (15, 15),
            "max_food": 4,
            "sight": 15,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8s-25x25-8p-5f-coop-v2",
        {
            "players": 8,
            "max_player_level": 3,
            "field_size": (25, 25),
            "max_food": 5,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-5s-25x25-8p-5f-coop-v2",
        {
            "players": 8,
            "max_player_level": 3,
            "field_size": (25, 25),
            "max_food": 5,
            "sight": 5,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7s-50x50-8p-5f-coop-v2",
        {
            "players": 8,
            "max_player_level": 3,
            "field_size": (50, 50),
            "max_food": 5,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-30x30-7p-4f-coop-v2",
        {
            "players": 7,
            "max_player_level": 3,
            "field_size": (30, 30),
            "max_food": 4,
            "sight": 30,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7s-30x30-7p-5f-coop-v2",
        {
            "players": 7,
            "max_player_level": 3,
            "field_size": (30, 30),
            "max_food": 5,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7s-30x30-7p-4f-coop-v2",
        {
            "players": 7,
            "max_player_level": 3,
            "field_size": (30, 30),
            "max_food": 4,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-4s-30x30-8p-5f-coop-v2",
        {
            "players": 8,
            "max_player_level": 3,
            "field_size": (30, 30),
            "max_food": 5,
            "sight": 4,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7s-15x15-5p-3f-coop-v2",
        {
            "players": 5,
            "max_player_level": 3,
            "field_size": (15, 15),
            "max_food": 3,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-11x11-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 2,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-4s-11x11-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 2,
            "sight": 4,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-9x9-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (9, 9),
            "max_food": 2,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-9x9-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (9, 9),
            "max_food": 2,
            "sight": 9,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-8x8-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 2,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 2,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-6x6-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (6, 6),
            "max_food": 2,
            "sight": 6,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-15x15-3p-5f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (15, 15),
            "max_food": 5,
            "sight": 15,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-15x15-3p-5f-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (15, 15),
            "max_food": 5,
            "sight": 15,
            "max_episode_steps": 50,
            "force_coop": False,
        },
    ),
    (
        "Foraging-6x6-3p-1f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (6, 6),
            "max_food": 1,
            "sight": 6,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7x7-3p-1f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (7, 7),
            "max_food": 1,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7x7-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (7, 7),
            "max_food": 2,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-7x7-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (7, 7),
            "max_food": 2,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-4p-2f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 2,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-4p-2f-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 2,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": False,
        },
    ),
    (
        "Foraging-8x8-4p-1f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 1,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-5x5-3p-2f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (5, 5),
            "max_food": 2,
            "sight": 5,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-5x5-3p-1f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (5, 5),
            "max_food": 1,
            "sight": 5,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-6p-1f-coop-v2",
        {
            "players": 6,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 1,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-2p-2f-coop-v2",
        {
            "players": 2,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 2,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-10x10-4p-1f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (10, 10),
            "max_food": 1,
            "sight": 10,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7x7-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (7, 7),
            "max_food": 3,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-9x9-4p-2f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (9, 9),
            "max_food": 2,
            "sight": 9,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-7s-20x20-5p-3f-coop-v2",
        {
            "players": 5,
            "max_player_level": 3,
            "field_size": (20, 20),
            "max_food": 3,
            "sight": 7,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-5s-20x20-5p-3f-coop-v2",
        {
            "players": 5,
            "max_player_level": 3,
            "field_size": (20, 20),
            "max_food": 3,
            "sight": 5,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-11x11-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 3,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-4s-11x11-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 3,
            "sight": 4,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-13x13-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 3,
            "sight": 13,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-11x11-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (11, 11),
            "max_food": 3,
            "sight": 11,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-9x9-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (9, 9),
            "max_food": 3,
            "sight": 9,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-5x5-4p-3f-coop-v2",
        {
            "players": 4,
            "max_player_level": 3,
            "field_size": (5, 5),
            "max_food": 3,
            "sight": 5,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-10x10-3p-3f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (10, 10),
            "max_food": 3,
            "sight": 10,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-12x12-2p-2f-coop-v2",
        {
            "players": 2,
            "max_player_level": 3,
            "field_size": (12, 12),
            "max_food": 2,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-6s-12x12-2p-2f-coop-v2",
        {
            "players": 2,
            "max_player_level": 3,
            "field_size": (12, 12),
            "max_food": 2,
            "sight": 6,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-12x12-2p-2f-coop-v2",
        {
            "players": 2,
            "max_player_level": 3,
            "field_size": (12, 12),
            "max_food": 2,
            "sight": 12,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-8x8-3p-1f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (8, 8),
            "max_food": 1,
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
    (
        "Foraging-2s-5x5-3p-1f-coop-v2",
        {
            "players": 3,
            "max_player_level": 3,
            "field_size": (5, 5),
            "max_food": 1,
            "sight": 2,
            "max_episode_steps": 50,
            "force_coop": True,
        },
    ),
]
