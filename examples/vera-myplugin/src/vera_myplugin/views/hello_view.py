"""Example view: a card that shows a message and counts clicks."""

from trame.ui.html import DivLayout

from ..widgets import HelloCard


def option_for(view_id):
    return {
        "name": f"vera_myplugin_hello_{view_id}",
        "label": "Hello",
        "icon": "mdi-hand-wave",
        "picker": False,  # this view does not use a dataset
    }


def initialize(server, registry, view_id):
    state = server.state
    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    count_key = f"vera_myplugin_count_{view_id}"
    state[count_key] = 0

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%;"
        HelloCard(
            message="Hello from vera-myplugin",  # fixed value
            count=(count_key,),  # bound to state
            dark=("dark_mode",),
            click=f"{count_key} += 1",  # runs in the browser on the widget's click event
        )
