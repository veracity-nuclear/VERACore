VERACore
========================================

VERACore is a Python application for visualization and engineering analyses of output data from VERA (Virtual Environment for Reactor Applications).
Implemented in Python, it provides instantaneous 2D and 3D images, 1D plots, and alphanumeric data from VERA multi-physics simulations.

Installing
----------------------------------------

VERACore can be installed via pip and can run locally or deployed as a service.
To use it locally within a virtual environment, you can run the following commands:

.. code-block:: console

    python3 -m venv ./vera-env
    source ./vera-env/bin/activate
    pip install -U pip
    pip install vera-core

    vera-core --app --data <path-to-vera-out-file>


Development
----------------------------------------

Setup a virtual environment with a modern Python 3.

.. code-block:: console

    python3 -m venv ./vera-env
    source ./vera-env/bin/activate
    pip install -U pip

Get the code base and build its widgets

.. code-block:: console

    git clone git@github.com:Kitware/VERACore.git
    cd VERACore

    # Build the custom UI widgets
    cd vue-components
    npm i
    npm run build
    # On Node 17 or later, if the build fails with error:0308010C, run instead:
    # NODE_OPTIONS=--openssl-legacy-provider npm run build
    cd ..

    # Install local repository into your venv
    pip install -e .

Run the application to test out your changes


.. code-block:: console

    vera-core --server

Writing plugins
----------------------------------------

A plugin adds views to the card menu without changing VERACore. It is a
separate Python package that VERACore finds when it is installed in the same
environment. A plugin can also ship its own Vue widgets, built with npm the
same way as VERACore's own components. Users who install a published plugin
do not need npm.

A complete example is in ``examples/vera-myplugin``. Copy it and rename
``myplugin`` everywhere to start a new plugin.

Layout
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

    vera-myplugin/
        pyproject.toml
        .gitignore
        vue-components/                  # widget source (an npm project)
            package.json
            vue.config.js
            babel.config.js
            src/
                use.js
                components/
                    index.js
                    ValueGrid/
                        index.vue
                        template.html
                        script.js
        src/vera_myplugin/
            __init__.py                  # empty
            views/                       # one module per view; each is an entry point
                __init__.py              # empty
                value_grid_view.py
            widgets/                     # Python widget classes and their built bundle
                __init__.py
                serve/                   # written by npm run build

Keep ``vue-components/`` outside the Python package, so ``node_modules`` is
never part of an install. Modules that are not views (a stream adapter,
shared helpers) go directly in ``src/vera_myplugin/``.

``pyproject.toml`` registers each view under the ``vera_core.views`` entry
point and includes the built bundle in the package:

.. code-block:: toml

    [build-system]
    requires = ["setuptools>=68"]
    build-backend = "setuptools.build_meta"

    [project]
    name = "vera-myplugin"
    version = "0.1.0"
    requires-python = ">=3.10"
    dependencies = [
        "vera-core>=2.1.0",  # raise to the first release with PluginElement and js_module
        "numpy",
    ]

    [project.entry-points."vera_core.views"]
    value_grid_view = "vera_myplugin.views.value_grid_view"

    [tool.setuptools.packages.find]
    where = ["src"]

    [tool.setuptools.package-data]
    "vera_myplugin.widgets" = ["serve/*"]

The ``package-data`` key is the subpackage that holds ``serve/``; it is quoted
because it contains a dot. A plugin with a stream adapter also registers it
under ``[project.entry-points."vera_core.adapters"]``.

``.gitignore`` should list ``vue-components/node_modules/``. Commit
``src/vera_myplugin/widgets/serve/`` if people install the plugin straight
from git (``pip install git+...``), so they do not need npm; leave it out if
you publish wheels built with ``npm run build`` and ``python -m build``.

The view
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A view module defines two functions:

``option_for(view_id) -> dict``
    Describes the view. Keys:

    - ``name`` (required): unique per view and card. Also the name of the
      view's UI template, so include ``view_id`` in it.
    - ``label`` (required): text in the card's view menu.
    - ``icon`` (required): an ``mdi-`` icon name.
    - ``allowed_categories``: dataset types the dataset picker offers, or
      ``None`` for all.
    - ``multi_picker`` (default ``False``): the card selects several datasets.
    - ``picker`` (default ``True``): ``False`` hides the dataset picker.
    - ``owns_color_bar`` (default ``False``): ``True`` means the view sets its
      own ``color_range_{view_id}_{g}`` values.

``initialize(server, registry, view_id)``
    Called once per card slot when the server starts. It must:

    1. Add ``option_for(view_id)`` to ``grid_options_{view_id}`` so the view
       appears in the card's menu.
    2. Create the state keys the view uses, named with ``view_id``.
    3. Register an update function with ``slot_router``.
    4. Build the UI with ``DivLayout(server, template_name=option["name"])``.

This view shows one 2D slice of the selected dataset with the plugin's
``ValueGrid`` widget and VERACore's shared color bar:

.. code-block:: python

    # src/vera_myplugin/views/value_grid_view.py
    import numpy as np
    from trame.ui.html import DivLayout
    from trame.widgets import html

    from vera_core.app.plugin_api import get_safe_idxs, is_non_active_view, slot_router
    from vera_core.widgets import vera

    from ..widgets import ValueGrid


    def option_for(view_id):
        return {
            "name": f"vera_myplugin_{view_id}",
            "label": "Value grid",
            "icon": "mdi-grid",
            "allowed_categories": None,
        }


    def _grid(dataset, layer):
        """2D list for the widget: the selected layer on axis 2, index 0 on later axes.

        Replace this with the slice your view needs. NaN becomes None (no color).
        """
        arr = np.asarray(dataset, dtype=float)
        if arr.ndim >= 3:
            arr = arr[:, :, min(layer, arr.shape[2] - 1)]
        while arr.ndim > 2:
            arr = arr[..., 0]
        arr = np.atleast_2d(arr)
        return [[None if np.isnan(v) else float(v) for v in row] for row in arr]


    def initialize(server, registry, view_id):
        state = server.state
        option = option_for(view_id)
        # Adds this view to the card's view menu.
        state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

        values_key = f"vera_myplugin_values_{view_id}"
        state.setdefault(values_key, [])

        def update():
            if is_non_active_view(state, view_id, option):
                return
            indices = get_safe_idxs(view_id, state, registry)
            if not indices:
                return
            _, _, layer, _, src_id, array_name, time, _ = indices
            try:
                dataset = registry.get(src_id).get_dataset(array_name, state_idx=time)
            except RuntimeError:
                return
            state[values_key] = _grid(dataset, layer)

        # Runs update() for this card when a global key or one of its own keys changes.
        slot_router(server, "vera_myplugin", ["selected_layer"]).add(
            view_id,
            update,
            [
                f"selected_array_{view_id}",
                f"selected_src_id_{view_id}",
                f"grid_view_{view_id}",
                f"locked_{view_id}",
            ],
        )

        with DivLayout(server, template_name=option["name"]) as layout:
            layout.root.style = "height: 100%; display: flex;"
            with html.Div(style="flex: 1; min-width: 0;"):
                ValueGrid(
                    value=(values_key, []),
                    color_preset=("color_preset",),
                    color_range=(f"color_range_{view_id}_0", [0, 1]),
                    dark=("dark_mode",),
                )
            with html.Div(style="flex: 0 0 70px; padding: 4px 0; display: flex;"):
                vera.VerticalColorMapEditor(
                    v_model=f"color_range_{view_id}_0",
                    color_preset=("color_preset",),
                    units=(f"color_units_{view_id}",),
                )

State a view can read. Keys ending in ``_{view_id}`` belong to one card:

- ``selected_src_id_{view_id}``, ``selected_array_{view_id}``,
  ``selected_group_{view_id}``: the card's dataset selection.
- ``color_range_{view_id}_{g}``: color range for energy group ``g``, kept up
  to date by VERACore unless ``owns_color_bar`` is set.
- ``color_units_{view_id}``: units of the selected dataset.
- ``selected_time``, ``selected_layer``, ``selected_i``, ``selected_j``,
  ``selected_assembly_ij``: the global selection. Use ``get_safe_idxs`` to
  read it, because a locked card keeps its own copy.
- ``color_preset``, ``dark_mode``: global display settings.

``vera_core.app.plugin_api`` lists the helpers a plugin may import. Import
from it rather than from VERACore's internal modules, which can change between
releases. The existing widgets in ``vera_core.widgets.vera`` (such as
``CoreView`` and ``VerticalColorMapEditor``) can be used in a plugin view as
they are.

The widget
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A plugin's widgets are Vue 2 components, built with npm and vue-cli into one
bundle, exactly like VERACore's own. The npm project lives in
``vue-components/``.

``package.json`` uses the same tools and versions as VERACore. In the
``build`` script, ``--name`` is the name the bundle registers under and
``--filename`` names the output files; both must be unique across plugins.
``NODE_OPTIONS=--openssl-legacy-provider`` lets these build tools run on
Node 17 and later (it works on macOS and Linux; on Windows, set the variable
separately and remove it from the script):

.. code-block:: json

    {
      "name": "vue-vera_myplugin",
      "private": true,
      "version": "0.0.0",
      "scripts": {
        "build": "NODE_OPTIONS=--openssl-legacy-provider vue-cli-service build --target lib --name vera_myplugin --filename vue-vera_myplugin src/use.js"
      },
      "dependencies": {
        "@kitware/vtk.js": "25.8.2",
        "core-js": "^3.6.5",
        "vue": "2.6.11"
      },
      "devDependencies": {
        "@vue/cli-plugin-babel": "~4.5.0",
        "@vue/cli-service": "~4.5.0",
        "vue-template-compiler": "2.6.11"
      }
    }

``vue.config.js`` writes the build into the ``widgets`` subpackage, and
``babel.config.js`` is the standard vue-cli one:

.. code-block:: javascript

    // vue.config.js
    const path = require('path');

    module.exports = {
      outputDir: path.resolve(__dirname, '../src/vera_myplugin/widgets/serve'),
    };

.. code-block:: javascript

    // babel.config.js
    module.exports = {
      presets: ['@vue/cli-plugin-babel/preset'],
    };

``src/use.js`` registers every component, exactly like VERACore's:

.. code-block:: javascript

    import components from './components';

    export function install(Vue) {
      Object.keys(components).forEach((name) => {
        Vue.component(name, components[name]);
      });
    }

``src/components/index.js`` maps each tag name to its component:

.. code-block:: javascript

    import ValueGrid from './ValueGrid';

    // Tag name -> component. Tags are global: start each with the plugin's name.
    export default {
      'vera-myplugin-value-grid': ValueGrid,
    };

Each component is a folder with ``index.vue``, ``template.html``,
``script.js`` and optionally ``style.css``, the same split VERACore uses:

.. code-block:: html

    <!-- index.vue -->
    <template src="./template.html" />
    <script src="./script.js" />

.. code-block:: html

    <!-- template.html -->
    <div style="width: 100%; height: 100%; overflow: auto;">
      <div v-for="(row, j) in value" :key="j" style="display: flex;">
        <div
          v-for="(v, i) in row"
          :key="i"
          :title="format(v)"
          :style="{ background: colors[j][i], width: '40px', height: '40px' }"
          @click="$emit('click', { i, j })"
        />
      </div>
    </div>

``script.js`` can import any npm package listed in ``package.json``. This one
uses vtk.js for the same color presets as VERACore's views:

.. code-block:: javascript

    import vtkColorMaps from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction/ColorMaps';
    import vtkColorTransferFunction from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction';

    export default {
      name: 'VeraMyPluginValueGrid',
      props: {
        value: { type: Array, default: () => [] }, // 2D: value[j][i]
        colorPreset: { type: String, default: 'jet' },
        colorRange: { type: Array, default: () => [0, 1] },
        decimals: { type: Number, default: 2 },
        dark: { type: Boolean, default: false },
      },
      computed: {
        colors() {
          // Same color presets as VERACore's views.
          const lut = vtkColorTransferFunction.newInstance();
          lut.applyColorMap(vtkColorMaps.getPresetByName(this.colorPreset));
          lut.setMappingRange(this.colorRange[0], this.colorRange[1]);
          lut.updateRange();
          const rgb = [];
          const toCss = (v) => {
            lut.getColor(v, rgb);
            const [r, g, b] = rgb.map((c) => Math.round(255 * c));
            return `rgb(${r},${g},${b})`;
          };
          return this.value.map((row) => row.map((v) => (v == null ? 'transparent' : toCss(v))));
        },
      },
      methods: {
        format(v) {
          return v == null ? '' : Number(v).toFixed(this.decimals);
        },
      },
    };

To add a stylesheet, add ``<style src="./style.css"></style>`` to
``index.vue``. The build then also writes ``vue-vera_myplugin.css``, which
must be listed in ``styles`` in ``widgets/__init__.py``.

The Python class names the tag, lists the props and events the view can
bind, and points to the built files with ``js_module``:

.. code-block:: python

    # src/vera_myplugin/widgets/__init__.py
    from pathlib import Path

    from vera_core.app.plugin_api import PluginElement, js_module

    # Built by `npm run build` in vue-components/.
    MODULE = js_module(
        "vera_myplugin",
        Path(__file__).with_name("serve"),
        ["vue-vera_myplugin.umd.min.js"],
        vue_use=["vera_myplugin"],
    )


    class ValueGrid(PluginElement):
        module = MODULE

        def __init__(self, **kwargs):
            super().__init__("vera-myplugin-value-grid", **kwargs)
            self._attr_names += [
                "value",
                ("color_preset", "colorPreset"),
                ("color_range", "colorRange"),
                "decimals",
                "dark",
            ]
            self._event_names += ["click"]

``js_module(name, folder, scripts, styles=(), vue_use=())`` serves the files
in ``folder``. ``vue_use`` is the build script's ``--name``. If a listed file
is missing, for example because the bundle was not built, the server stops at
startup and names the file.

Each entry in ``_attr_names`` maps a Python keyword to a Vue prop. A plain
string is used for both; a pair ``(python_name, vueName)`` maps snake case to
camel case. In the view, pass ``(state_key, default)`` to bind a prop to
state, or a plain value to set it once.

Rules for widgets:

- Use Vue 2 and, in templates, Vuetify 2 components, matching VERACore.
- Create widgets inside ``initialize()``.
- Run ``npm run build`` after every change under ``vue-components/``, then
  reload the browser.
- Errors in a widget appear in the browser console.

Names
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Component tags, bundle names (``--name``), ``js_module`` names,
``slot_router`` names and state keys are shared by VERACore and every
installed plugin. Start each with the plugin's name (``vera-myplugin-...``
for tags, ``vera_myplugin...`` for the rest). VERACore stops at startup if
two views use the same ``name``, but it does not detect clashes in the other
names.

Build, install and test
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: console

    cd vera-myplugin/vue-components
    npm i
    npm run build
    cd ..
    pip install -e .
    vera-core --server

Open a card's view menu and choose the plugin's view. After a change under
``vue-components/``, run ``npm run build`` and reload the browser (use a hard
reload if the browser cached the old files). After a change to Python files,
restart the server. After adding or renaming a view, run ``pip install -e .``
again so its entry point is registered.

To share the plugin, run ``npm run build`` and then publish it as a normal
Python package (``python -m build``). The wheel contains the built ``serve/``
files, so users install it with ``pip install vera-myplugin`` in the same
environment as VERACore.

Troubleshooting:

- ``error:0308010C:digital envelope routines::unsupported`` during
  ``npm run build``: the build ran without
  ``NODE_OPTIONS=--openssl-legacy-provider``. A failed build also deletes the
  previous output folder.
- ``'.../vera_core/module/serve' does not exist`` at startup: VERACore's own
  bundle is missing. Rebuild it as described under Development.
- ``js_module '...': ... not found`` at startup: the plugin's bundle is
  missing or was written somewhere else. Check ``outputDir`` in
  ``vue.config.js`` and run ``npm run build``.
- The browser stops at "Loading...": start with ``VERACORE_PLUGINS=off``. If
  it still stops, the problem is in VERACore's build; otherwise look for the
  first red error in the browser console with plugins on.
- The view is missing from the card menu: run ``pip install -e .`` again in
  the plugin folder.

Licensing
----------------------------------------

VERACore is provided as an open source solution and follows the `Apache Software License <https://github.com/Kitware/VERACore/blob/master/LICENSE>`_
