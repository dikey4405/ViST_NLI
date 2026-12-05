from ..aligned_common.config import load_config as _load_config


def load_config(path):
    return _load_config(path, expected_pipeline="mdeberta_whisper")
