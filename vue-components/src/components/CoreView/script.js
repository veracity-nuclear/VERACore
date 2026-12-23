import { LookupTable } from '../../utils/Colors';
import { toImageURL } from '../../utils/ImageGenerator';
import { fitFontSize, formatValue } from '../../utils/format';

const CELL = 30; // unscaled px per assembly
const LABEL_MAX_SIZE = 13; // unscaled px
// A node smaller than this on screen cannot hold a legible number.
const MIN_NODE_PX = 22;
const MAX_LABELS = 4000;
// Beyond nodal (2x2) there are too many values in a cell to label.
const MAX_LABEL_SIDE = 2;

// Each assembly carries its own ring, so a boundary between two of them shows
// twice this and the outer edge shows one. Thickness is on-screen px, inverted
// through the frame scale, and capped so it cannot swallow a shrunken cell.
const SEPARATOR_PX = 1;
const SEPARATOR_MAX = CELL / 8;
const SEPARATOR_DARK = '#121212';
const SEPARATOR_LIGHT = '#e0e0e0';
const HIGHLIGHT_PX = 2;

const EMPTY_CORE = { url: null, filled: new Uint8Array(0), rows: 0, cols: 0 };

// Hex cores arrive in doubled coordinates: each assembly sits on the array cell
// at its center, with empty cells between neighbors. Shapes are drawn around
// those centers. They come out regular on screen when aspectRatio is
// (sqrt(3) / 2) * (row pitch / column pitch), which the file supplies.
const SHAPED = ['hexagon', 'cylinder'];
// The circle inscribed in the hexagon, as a fraction of the hexagon's half-width.
const INSCRIBED = Math.sqrt(3) / 2;
const NO_PAD = { x: 0, y: 0 };

const OUTLINE_STYLE = {
  position: 'absolute',
  top: '0',
  left: '0',
  width: '100%',
  height: '100%',
  overflow: 'visible',
  pointerEvents: 'none',
};

// Per-cell CSS colors read from a decoded core image (one pixel per cell).
function readCellColors(img, rows, cols, canvas) {
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cols, rows);
  ctx.drawImage(img, 0, 0, cols, rows);
  const px = ctx.getImageData(0, 0, cols, rows).data;
  const colors = new Array(rows * cols);
  for (let k = 0; k < colors.length; k++) {
    const p = 4 * k;
    colors[k] = `rgba(${px[p]},${px[p + 1]},${px[p + 2]},${px[p + 3] / 255})`;
  }
  return colors;
}

// Layout is inline rather than class-based: a <style> block on this component
// is not applied by the build, so anything layout-critical must be bound.
const HEADER_STYLE = {
  position: 'absolute',
  width: `${CELL}px`,
  height: `${CELL}px`,
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  fontSize: '12px',
  letterSpacing: '0.5px',
  whiteSpace: 'nowrap',
  pointerEvents: 'none',
};

const IMAGE_STYLE = {
  position: 'absolute',
  top: '0',
  left: '0',
  width: '100%',
  height: '100%',
  pointerEvents: 'none',
  imageRendering: 'pixelated',
};

const NOTE_STYLE = {
  position: 'absolute',
  left: '50%',
  bottom: '2px',
  transform: 'translateX(-50%)',
  whiteSpace: 'nowrap',
  pointerEvents: 'none',
  fontSize: '11px',
  opacity: 0.6,
};

const VALUE_STYLE = {
  position: 'absolute',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  whiteSpace: 'nowrap',
  pointerEvents: 'none',
  color: '#000',
  textShadow: '0 0 2px rgba(255,255,255,0.85), 0 0 2px rgba(255,255,255,0.85)',
};

// Assembly names sit centered under their cell and may run into neighbors.
const NAME_STYLE = {
  position: 'absolute',
  transform: 'translateX(-50%)',
  whiteSpace: 'nowrap',
  pointerEvents: 'none',
  fontSize: '10px',
  lineHeight: '12px',
};

// Names inside a shaped assembly sit on its color, so they get the value look.
const SHAPED_NAME_STYLE = {
  ...NAME_STYLE,
  transform: 'translate(-50%, -50%)',
  color: VALUE_STYLE.color,
  textShadow: VALUE_STYLE.textShadow,
};

export default {
  name: 'VeraCore',
  props: {
    value: {
      type: Array,
      default: () => [[[], [], []], [[], []], [[]]],
    },
    selectedI: { type: Number, default: -1 },
    selectedJ: { type: Number, default: -1 },
    colorPreset: { type: String, default: 'erdc_rainbow_bright' },
    colorRange: { type: Array, default: () => [0, 1] },
    activeStyle: {
      type: Object,
      default: () => ({}),
    },
    xLabels: { type: Array, default: () => ['H', 'G', 'F', 'E', 'D', 'C', 'B', 'A'] },
    yLabels: { type: Array, default: () => ['8', '9', '10', '11', '12', '13', '14', '15'] },
    // Rows x cols of names; when non-empty they replace the x/y headers.
    cellNames: { type: Array, default: () => [] },
    assemblySize: { type: Number, default: 0 },
    coreCols: { type: Number, default: 0 },
    busy: { type: Boolean, default: false },
    aspectRatio: { type: Number, default: 1 },
    dark: { type: Boolean, default: false },
    showLabels: { type: Boolean, default: false },
    decimals: { type: Number, default: 2 },
    // 'rectangular', 'hexagon' or 'cylinder'.
    assemblyShape: { type: String, default: 'rectangular' },
  },
  data() {
    return {
      activeI: this.selectedI,
      activeJ: this.selectedJ,
      overFilled: false,
      scale: 1,
      // Bumped when the lookup table is mutated outside Vue's reactivity.
      revision: 0,
      // Shaped cores: { colors, rows, cols } of the last decoded core image.
      // Replaced in one step, so the old colors stay up until the new are ready.
      cellColors: null,
    };
  },
  watch: {
    selectedI(i) {
      this.activeI = i;
    },
    selectedJ(j) {
      this.activeJ = j;
    },
    aspectRatio() {
      this.resize();
    },
    frameWidth() {
      this.resize();
    },
    frameHeight() {
      this.resize();
    },
    dark() {
      this.updateNanColor();
      this.revision++;
    },
    hexCore(core) {
      this.loadCellColors(core);
    },
  },
  computed: {
    imageStyle() {
      return IMAGE_STYLE;
    },
    noteStyle() {
      return NOTE_STYLE;
    },
    coreWidth() {
      return this.coreCols || (this.value || []).reduce((m, r) => Math.max(m, r.length), 0);
    },
    coreHeight() {
      return (this.value || []).length;
    },
    hasNames() {
      return (this.cellNames || []).length > 0;
    },
    // Header column/row when using x/y labels; none when names replace them.
    headerSize() {
      return this.hasNames ? 0 : CELL;
    },
    frameCols() {
      return this.coreWidth + (this.hasNames ? 0 : 1);
    },
    // The extra row holds the x header, or the names under the last row.
    // Shaped assemblies carry their names inside, so they need no name row.
    frameRows() {
      return this.coreHeight + (this.hex && this.hasNames ? 0 : 1);
    },
    // Shapes only replace squares for one value per assembly; pin and nodal
    // data keep the square layout.
    shaped() {
      return SHAPED.includes(this.assemblyShape) && this.assemblySize <= 1;
    },
    // Shape size from the lattice pitch: the smallest gap between used columns
    // (px) and between assemblies in one column (py). Half-width a and
    // half-height b make neighbors touch; pad is how far the edge shapes
    // reach past the cell grid.
    hex() {
      if (!this.shaped) {
        return null;
      }
      const { filled, rows, cols } = this.core;
      let px = Infinity;
      let py = Infinity;
      let lastCol = -1;
      for (let i = 0; i < cols; i++) {
        let lastRow = -1;
        for (let j = 0; j < rows; j++) {
          if (!filled[j * cols + i]) {
            continue;
          }
          if (lastRow >= 0) {
            py = Math.min(py, j - lastRow);
          }
          lastRow = j;
        }
        if (lastRow < 0) {
          continue;
        }
        if (lastCol >= 0) {
          px = Math.min(px, i - lastCol);
        }
        lastCol = i;
      }
      const a = (2 / 3) * (Number.isFinite(px) ? px : 1) * CELL;
      const b = ((Number.isFinite(py) ? py : 2) / 2) * CELL;
      const cylinder = this.assemblyShape === 'cylinder';
      return {
        a,
        b,
        rx: INSCRIBED * a,
        cylinder,
        pad: { x: Math.max(0, a - CELL / 2), y: Math.max(0, b - CELL / 2) },
      };
    },
    pad() {
      return this.hex ? this.hex.pad : NO_PAD;
    },
    frameWidth() {
      return this.frameCols * CELL + 2 * this.pad.x;
    },
    frameHeight() {
      return this.frameRows * CELL + 2 * this.pad.y;
    },
    // The core image to color shapes from; null when not shaped.
    hexCore() {
      return this.hex ? this.core : null;
    },
    hexCells() {
      if (!this.hex) {
        return [];
      }
      const { filled, rows, cols } = this.core;
      const shown = this.cellColors;
      const colors = shown && shown.rows === rows && shown.cols === cols ? shown.colors : null;
      const out = [];
      for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) {
          const k = j * cols + i;
          if (!filled[k]) {
            continue;
          }
          const { x, y } = this.center(i, j);
          out.push({
            key: `h${j}_${i}`,
            path: this.shapePath(x, y),
            fill: colors ? colors[k] : 'none',
          });
        }
      }
      return out;
    },
    // Every outline in one path; stroke widths are on-screen px.
    outline() {
      return {
        d: this.hexCells.map((cell) => cell.path).join(''),
        color: this.dark ? SEPARATOR_DARK : SEPARATOR_LIGHT,
        width: this.deviceToUnits(SEPARATOR_PX, SEPARATOR_MAX).h,
      };
    },
    hexHighlight() {
      const { rows, cols } = this.core;
      const i = this.activeI;
      const j = this.activeJ;
      if (!this.hex || i < 0 || j < 0 || i >= cols || j >= rows) {
        return null;
      }
      const { x, y } = this.center(i, j);
      return {
        d: this.shapePath(x, y),
        color: this.activeStyle.borderColor || (this.dark ? 'white' : 'black'),
        width: this.deviceToUnits(HIGHLIGHT_PX, SEPARATOR_MAX).h,
      };
    },
    colorMap() {
      return this.table().update(this.colorPreset, this.colorRange);
    },
    // One image for the whole core. Node n sits where the old per-cell call
    // drew it: row-major from the top-left of its assembly.
    core() {
      this.revision;
      const value = this.value || [];
      const rows = this.coreHeight;
      const cols = this.coreWidth;
      const side = this.assemblySize || 1;
      if (!rows || !cols) {
        return EMPTY_CORE;
      }
      const width = cols * side;
      const height = rows * side;
      const pixels = new Float64Array(width * height).fill(NaN);
      const filled = new Uint8Array(rows * cols);
      const nodes = side * side;
      for (let j = 0; j < rows; j++) {
        const line = value[j] || [];
        const stop = Math.min(cols, line.length);
        for (let i = 0; i < stop; i++) {
          const cell = line[i];
          if (!Array.isArray(cell) || !cell.length) {
            continue;
          }
          filled[j * cols + i] = 1;
          const base = j * side * width + i * side;
          for (let n = 0; n < cell.length && n < nodes; n++) {
            const v = cell[n];
            pixels[base + Math.floor(n / side) * width + (n % side)] = Number.isFinite(v) ? v : NaN;
          }
        }
      }
      return { url: toImageURL(this.colorMap, pixels, width, height), filled, rows, cols };
    },
    // Assembly-valued (1x1) and nodal (2x2) cells hold few enough values to
    // label; pin and channel cells do not.
    canLabel() {
      return this.assemblySize > 0 && this.assemblySize <= MAX_LABEL_SIDE;
    },
    showValues() {
      return this.showLabels && this.canLabel;
    },
    labelsHidden() {
      if (!this.showValues) {
        return false;
      }
      const side = this.assemblySize;
      const node = this.hex ? this.hex.a : CELL / side;
      const onScreen = node * Math.min(this.scale, this.scale * (this.aspectRatio || 1));
      const count = this.coreHeight * this.coreWidth * side * side;
      return onScreen < MIN_NODE_PX || count > MAX_LABELS;
    },
    cellLabels() {
      if (!this.showValues || this.labelsHidden) {
        return [];
      }
      const side = this.assemblySize;
      const out = [];
      const value = this.value || [];
      for (let j = 0; j < value.length; j++) {
        const line = value[j] || [];
        for (let i = 0; i < line.length; i++) {
          const cell = line[i];
          if (!Array.isArray(cell) || !cell.length) {
            continue;
          }
          for (let n = 0; n < cell.length; n++) {
            const text = formatValue(cell[n], this.decimals);
            if (!text) {
              continue;
            }
            const box = this.valueBox(i, j, n, side);
            out.push({
              key: `${j}_${i}_${n}`,
              text,
              style: {
                ...VALUE_STYLE,
                left: `${box.left}px`,
                top: `${box.top}px`,
                width: `${box.width}px`,
                height: `${box.height}px`,
                fontSize: `${fitFontSize(text, LABEL_MAX_SIZE, box.width * 0.9)}px`,
              },
            });
          }
        }
      }
      return out;
    },
    nameLabels() {
      const out = [];
      const names = this.cellNames || [];
      const color = this.dark ? '#fff' : '#000';
      for (let j = 0; j < names.length; j++) {
        const line = names[j] || [];
        for (let i = 0; i < line.length; i++) {
          if (!line[i]) {
            continue;
          }
          const active = i === this.activeI && j === this.activeJ;
          const fontWeight = active ? 700 : 400;
          let style;
          if (this.hex) {
            // Below the value when both show, centered otherwise.
            const { x, y } = this.center(i, j);
            const below = this.cellLabels.length ? 0.35 * this.hex.b : 0;
            style = { ...SHAPED_NAME_STYLE, left: `${x}px`, top: `${y + below}px`, fontWeight };
          } else {
            style = {
              ...NAME_STYLE,
              left: `${(i + 0.5) * CELL}px`,
              top: `${(j + 1) * CELL}px`,
              color,
              fontWeight,
            };
          }
          out.push({ key: `n${j}_${i}`, text: line[i], style });
        }
      }
      return out;
    },
    frameStyle() {
      const ar = this.aspectRatio || 1;
      return {
        position: 'absolute',
        top: '50%',
        left: '50%',
        width: `${this.frameWidth}px`,
        height: `${this.frameHeight}px`,
        transform: `translate(-50%, -50%) scale(${ar * this.scale}, ${this.scale})`,
        transformOrigin: 'center center',
      };
    },
    dataStyle() {
      return {
        position: 'absolute',
        left: `${this.headerSize}px`,
        top: `${this.headerSize}px`,
        width: `${this.coreWidth * CELL + 2 * this.pad.x}px`,
        height: `${this.coreHeight * CELL + 2 * this.pad.y}px`,
      };
    },
    outlineStyle() {
      return OUTLINE_STYLE;
    },
    gridStyle() {
      const { v, h } = this.deviceToUnits(SEPARATOR_PX, SEPARATOR_MAX);
      const c = this.dark ? SEPARATOR_DARK : SEPARATOR_LIGHT;
      return {
        position: 'absolute',
        top: '0',
        left: '0',
        width: '100%',
        height: '100%',
        pointerEvents: 'none',
        backgroundImage: `${this.ring(v, 'right', c)},${this.ring(h, 'bottom', c)}`,
      };
    },
    highlightStyle() {
      const { rows, cols } = this.core;
      if (this.activeI < 0 || this.activeJ < 0 || this.activeI >= cols || this.activeJ >= rows) {
        return { display: 'none' };
      }
      const { v, h } = this.deviceToUnits(HIGHLIGHT_PX, SEPARATOR_MAX);
      return {
        position: 'absolute',
        pointerEvents: 'none',
        left: `${this.activeI * CELL}px`,
        top: `${this.activeJ * CELL}px`,
        width: `${CELL}px`,
        height: `${CELL}px`,
        boxSizing: 'border-box',
        borderStyle: 'solid',
        borderWidth: `${h}px ${v}px`,
        borderColor: this.dark ? 'white' : 'black',
        ...this.activeStyle,
      };
    },
  },
  created() {
    this.resizeObserver = new ResizeObserver(() => this.resize());
  },
  mounted() {
    this.measureTarget = this.$el.parentElement || this.$el;
    this.resizeObserver.observe(this.measureTarget);
    this.$nextTick(() => this.resize());
    this.loadCellColors(this.hexCore);
  },
  beforeDestroy() {
    this.resizeObserver.disconnect();
    this.resizeObserver = null;
  },
  methods: {
    // Decode off screen, then swap every shape's color at once. Results for a
    // core image that has since been replaced are dropped.
    async loadCellColors(core) {
      if (!core || !core.url) {
        return;
      }
      const img = new Image();
      img.src = core.url;
      try {
        await img.decode();
      } catch (e) {
        return;
      }
      if (core !== this.hexCore) {
        return;
      }
      this.cellCanvas = this.cellCanvas || document.createElement('canvas');
      const { rows, cols } = core;
      const colors = readCellColors(img, rows, cols, this.cellCanvas);
      this.cellColors = Object.freeze({ colors: Object.freeze(colors), rows, cols });
    },
    resize() {
      const target = this.measureTarget || this.$el;
      const { width, height } = target.getBoundingClientRect();
      if (width < 1 || height < 1 || !this.coreWidth || !this.coreHeight) {
        return;
      }
      const ar = this.aspectRatio || 1;
      this.scale = Math.min(width / (this.frameWidth * ar), height / this.frameHeight);
    },
    // Center of array cell (i, j) in data-layer units.
    center(i, j) {
      return { x: this.pad.x + (i + 0.5) * CELL, y: this.pad.y + (j + 0.5) * CELL };
    },
    // Flat-top hexagon, or the ellipse inscribed in it, around (x, y).
    shapePath(x, y) {
      const { a, b, rx, cylinder } = this.hex;
      if (cylinder) {
        return `M${x - rx},${y}A${rx},${b} 0 1 0 ${x + rx},${y}A${rx},${b} 0 1 0 ${x - rx},${y}Z`;
      }
      const h = a / 2;
      return `M${x - a},${y}L${x - h},${y - b}L${x + h},${y - b}L${x + a},${y}L${x + h},${y +
        b}L${x - h},${y + b}Z`;
    },
    valueBox(i, j, n, side) {
      if (this.hex) {
        // The flat top of the hexagon is a wide; the value sits above any name.
        const { x, y } = this.center(i, j);
        const width = this.hex.a;
        const above = this.hasNames ? 0.3 * this.hex.b : 0;
        return { left: x - width / 2, top: y - above - CELL / 2, width, height: CELL };
      }
      const node = CELL / side;
      return {
        left: (i * side + (n % side)) * node,
        top: (j * side + Math.floor(n / side)) * node,
        width: node,
        height: node,
      };
    },
    // The filled assembly whose shape contains (x, y). Shapes reach past
    // their own cell, so nearby cells are checked too.
    shapeAt(x, y) {
      const { a, b, rx, cylinder } = this.hex;
      const ci = Math.floor((x - this.pad.x) / CELL);
      const cj = Math.floor((y - this.pad.y) / CELL);
      const ri = Math.ceil(a / CELL);
      const rj = Math.ceil(b / CELL);
      for (let j = cj - rj; j <= cj + rj; j++) {
        for (let i = ci - ri; i <= ci + ri; i++) {
          if (!this.isFilled(i, j)) {
            continue;
          }
          const c = this.center(i, j);
          const w = Math.abs(y - c.y) / b;
          const inside = cylinder
            ? (Math.abs(x - c.x) / rx) ** 2 + w ** 2 <= 1
            : w <= 1 && Math.abs(x - c.x) / a + w / 2 <= 1;
          if (inside) {
            return { i, j };
          }
        }
      }
      return null;
    },
    // On-screen px to frame units. The axes scale unequally, so a line that
    // should look square needs a different width on each.
    deviceToUnits(px, cap) {
      const t = this.scale || 1;
      const ar = this.aspectRatio || 1;
      return { v: Math.min(cap, px / (ar * t)), h: Math.min(cap, px / t) };
    },
    // A line on both edges of every cell, so each assembly gets a full ring.
    ring(w, direction, color) {
      return (
        `repeating-linear-gradient(to ${direction},` +
        ` ${color} 0, ${color} ${w}px,` +
        ` transparent ${w}px, transparent ${CELL - w}px,` +
        ` ${color} ${CELL - w}px, ${color} ${CELL}px)`
      );
    },
    headerStyle(offset, active) {
      return {
        ...HEADER_STYLE,
        ...offset,
        opacity: active ? 1 : 0.75,
        fontWeight: active ? 700 : 400,
      };
    },
    xLabelStyle(i) {
      const left = (i + 1) * CELL + this.pad.x;
      return this.headerStyle({ left: `${left}px`, top: '0' }, i === this.activeI);
    },
    yLabelStyle(j) {
      const top = (j + 1) * CELL + this.pad.y;
      return this.headerStyle({ left: '0', top: `${top}px` }, j === this.activeJ);
    },
    isFilled(i, j) {
      const { filled, rows, cols } = this.core;
      return i >= 0 && j >= 0 && i < cols && j < rows && filled[j * cols + i] === 1;
    },
    // offsetX/offsetY are in the data layer's own untransformed coordinate
    // space, so the frame scale does not need to be undone here.
    cellAt(event) {
      if (this.hex) {
        return this.shapeAt(event.offsetX, event.offsetY);
      }
      const i = Math.floor(event.offsetX / CELL);
      const j = Math.floor(event.offsetY / CELL);
      return this.isFilled(i, j) ? { i, j } : null;
    },
    onHover(event) {
      const cell = this.cellAt(event);
      this.overFilled = !!cell;
      if (!cell) {
        this.exit();
        return;
      }
      this.activeI = cell.i;
      this.activeJ = cell.j;
    },
    onClick(event) {
      const cell = this.cellAt(event);
      if (cell) {
        this.$emit('click', cell);
      }
    },
    exit() {
      this.activeI = this.selectedI;
      this.activeJ = this.selectedJ;
      this.overFilled = false;
    },
    // Built on first use: watchers read their values before created() runs,
    // and on a hex core the frame-size watchers reach the color map.
    table() {
      if (!this.lookupTable) {
        this.lookupTable = new LookupTable(this.colorPreset, this.colorRange);
        this.updateNanColor();
      }
      return this.lookupTable;
    },
    updateNanColor() {
      if (this.dark) {
        this.table().setNanColor(30 / 255, 30 / 255, 30 / 255, 1);
      } else {
        this.table().setNanColor(1, 1, 1, 1);
      }
    },
  },
};
