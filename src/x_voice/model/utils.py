"""Small dependency shim required by the upstream X-Voice model modules."""


def is_package_available(package_name: str) -> bool:
    try:
        from importlib.util import find_spec

        return find_spec(package_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
