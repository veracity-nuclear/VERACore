from pathlib import Path

from vera_core.app.plugin_api import PluginElement, js_module

# Files written by `npm run build` in vue-components/.
MODULE = js_module(
    "vera_myplugin",
    Path(__file__).with_name("serve"),
    ["vue-vera_myplugin.umd.min.js"],
    styles=["vue-vera_myplugin.css"],
    vue_use=["vera_myplugin"],
)


class HelloCard(PluginElement):
    module = MODULE

    def __init__(self, **kwargs):
        super().__init__("vera-myplugin-hello-card", **kwargs)
        self._attr_names += ["message", "count", "dark"]
        self._event_names += ["click"]
