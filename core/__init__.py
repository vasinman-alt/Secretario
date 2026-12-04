"""Secretario core package.

Ленивые экспорты: тяжёлые модули не загружаются, пока не запрошены.
"""

__version__ = "2.1.0"


def __getattr__(name):
    if name == "AppConfig":
        from core.config import AppConfig
        return AppConfig
    if name == "Config":
        from core.config import Config
        return Config
    if name == "ModelManager":
        from core.manager import ModelManager
        return ModelManager
    raise AttributeError(f"module 'core' has no attribute {name!r}")


def __dir__():
    return ["__version__", "AppConfig", "Config", "ModelManager"]