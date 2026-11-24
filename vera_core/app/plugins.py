import os
from importlib.metadata import entry_points

GROUP = "vera_core.views"


class PluginError(Exception):
    pass


def discover_view_modules():
    """View modules from installed plugins, sorted by entry-point name."""
    if os.environ.get("VERACORE_PLUGINS", "").strip().lower() == "off":
        return []
    modules = []
    for ep in sorted(entry_points(group=GROUP), key=lambda ep: ep.name):
        try:
            module = ep.load()
        except Exception as e:
            raise PluginError(f"view plugin '{ep.name}' ({ep.value}) failed to import: {e}") from e
        for attr in ("option_for", "initialize"):
            if not callable(getattr(module, attr, None)):
                raise PluginError(f"view plugin '{ep.name}' ({ep.value}) has no {attr}()")
        modules.append(module)
    return modules


def check_unique_names(modules):
    """Two modules with the same option name would share one UI template."""
    seen = {}
    for m in modules:
        name = m.option_for("1")["name"]
        if name in seen:
            raise PluginError(f"view name '{name}' defined by {seen[name]} and {m.__name__}")
        seen[name] = m.__name__
