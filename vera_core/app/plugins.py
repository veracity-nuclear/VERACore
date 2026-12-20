import os
from importlib.metadata import entry_points

from vera_core.data.readers.stream_adapter import StreamAdapter

VIEW_GROUP = "vera_core.views"
ADAPTER_GROUP = "vera_core.adapters"


class PluginError(Exception):
    pass


def _load_plugins(group, kind):
    """(entry point, loaded object) for installed plugins, sorted by name."""
    if os.environ.get("VERACORE_PLUGINS", "").strip().lower() == "off":
        return
    for ep in sorted(entry_points(group=group), key=lambda ep: ep.name):
        try:
            plugin = ep.load()
        except Exception as e:
            raise PluginError(
                f"{kind} plugin '{ep.name}' ({ep.value}) failed to import: {e}"
            ) from e
        yield ep, plugin


def discover_view_modules():
    """View modules from installed plugins, sorted by entry-point name."""
    modules = []
    for ep, module in _load_plugins(VIEW_GROUP, "view"):
        for attr in ("option_for", "initialize"):
            if not callable(getattr(module, attr, None)):
                raise PluginError(f"view plugin '{ep.name}' ({ep.value}) has no {attr}()")
        modules.append(module)
    return modules


def discover_adapters() -> dict[str, type[StreamAdapter]]:
    """Stream adapter classes from installed plugins, by entry-point name."""
    adapters = {}
    for ep, adapter in _load_plugins(ADAPTER_GROUP, "adapter"):
        if not (isinstance(adapter, type) and issubclass(adapter, StreamAdapter)):
            raise PluginError(
                f"adapter plugin '{ep.name}' ({ep.value}) is not a StreamAdapter subclass"
            )
        if ep.name in adapters:
            raise PluginError(f"adapter name '{ep.name}' is registered twice")
        adapters[ep.name] = adapter
    return adapters


def check_unique_names(modules):
    """Two modules with the same option name would share one UI template."""
    seen = {}
    for m in modules:
        name = m.option_for("1")["name"]
        if name in seen:
            raise PluginError(f"view name '{name}' defined by {seen[name]} and {m.__name__}")
        seen[name] = m.__name__
