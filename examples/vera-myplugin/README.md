# vera-myplugin

Minimal VERACore plugin: one view ("Hello") and one Vue widget.

    pyproject.toml                      registers the view; ships the built widget
    src/vera_myplugin/views/            views, one module per entry point
    src/vera_myplugin/widgets/          Python widget classes; serve/ holds the build
    vue-components/                     the widgets' Vue source

## Build and install

    cd vue-components
    npm i
    npm run build
    cd ..
    pip install -e .

Then run `vera-core --server` and pick "Hello" in a card's view menu.

## Change it

- Widget (anything in `vue-components/`): `npm run build`, then reload the browser.
- Python: restart the server.
- New or renamed view: add it under `[project.entry-points."vera_core.views"]`, then `pip install -e .`.

To start a new plugin, copy this folder and replace `myplugin` everywhere.
