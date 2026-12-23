import vtkColorMaps from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction/ColorMaps';
import vtkColorTransferFunction from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction';

import { fitFontSize, formatValue } from '../../utils/format';

const LABEL_MAX_SIZE = 12;
const LABEL_WIDTH = 26;

const SHAPED = ['hexagon', 'cylinder'];
const SHAPE_R = 38; // hexagon circumradius
const SHAPE_HALF_HEIGHT = (SHAPE_R * Math.sqrt(3)) / 2; // also the cylinder radius
const SHAPE_VIEWBOX = '-40 -40 80 80';
const SHAPE_LABEL_MAX_SIZE = 7;
const SHAPE_HALO = 0.15;
const HEX_PATH = (() => {
  const r = SHAPE_R;
  const h = SHAPE_HALF_HEIGHT;
  return `M${-r},0L${-r / 2},${-h}L${r / 2},${-h}L${r},0L${r / 2},${h}L${-r / 2},${h}Z`;
})();
const CIRCLE_PATH = (() => {
  const r = SHAPE_HALF_HEIGHT;
  return `M${-r},0A${r},${r} 0 1 0 ${r},0A${r},${r} 0 1 0 ${-r},0Z`;
})();

export default {
  name: 'VeraAssembly',
  props: {
    value: {
      type: Array,
      default: () => [0, 1, 1, 0],
    },
    selectedI: {
      type: Number,
      default: -1,
    },
    selectedJ: {
      type: Number,
      default: -1,
    },
    colorPreset: {
      type: String,
      default: 'erdc_rainbow_bright',
    },
    colorRange: {
      type: Array,
      default: () => [0, 1],
    },
    activeStyle: {
      type: Object,
      default: () => ({}),
    },
    busy: {
      type: Boolean,
      default: false,
    },
    dark: {
      type: Boolean,
      default: false,
    },
    decimals: {
      type: Number,
      default: 2,
    },
    // 'rectangular', 'hexagon' or 'cylinder'.
    assemblyShape: {
      type: String,
      default: 'rectangular',
    },
  },
  watch: {
    selectedI(i) {
      this.activeI = i + 1;
    },
    selectedJ(j) {
      this.activeJ = j + 1;
    },
    value() {
      this.updateColors();
    },
    colorPreset() {
      this.updateLookupTable();
      this.updateColors();
    },
    colorRange() {
      this.updateLookupTable();
      this.updateColors();
    },
    dark() {
      this.updateLookupTable();
      this.updateColors();
    },
    sideCount() {
      this.resize();
    },
  },
  data() {
    return {
      activeI: this.selectedI + 1,
      activeJ: this.selectedJ + 1,
      colors: [],
      sizeStyle: { width: '100px', height: '100px' },
      scaleStyle: { scale: 0.5 },
    };
  },
  computed: {
    sideCount() {
      return Math.sqrt(this.value.length);
    },
    // Pin lattices stay square; only a single value takes the assembly's shape.
    shaped() {
      return SHAPED.includes(this.assemblyShape) && this.value.length === 1;
    },
    shapeViewBox() {
      return SHAPE_VIEWBOX;
    },
    shapePath() {
      return this.assemblyShape === 'cylinder' ? CIRCLE_PATH : HEX_PATH;
    },
    shapeStroke() {
      const active = this.activeI === 1 && this.activeJ === 1;
      if (!active) {
        return { color: this.dark ? '#555' : '#bdbdbd', width: 1 };
      }
      return {
        color: this.activeStyle.outlineColor || (this.dark ? 'white' : 'black'),
        width: 3,
      };
    },
    shapeValueStyle() {
      const size = fitFontSize(this.toValue(1, 1), SHAPE_LABEL_MAX_SIZE, SHAPE_R);
      return {
        fontSize: `${size.toFixed(1)}px`,
        fill: 'black',
        stroke: 'rgba(255,255,255,0.7)',
        strokeWidth: `${(size * SHAPE_HALO).toFixed(2)}px`,
        strokeLinejoin: 'round',
        paintOrder: 'stroke',
        pointerEvents: 'none',
      };
    },
  },
  created() {
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.lookupTable = vtkColorTransferFunction.newInstance();
    this.updateLookupTable();
    this.updateColors();
  },
  mounted() {
    this.resizeObserver.observe(this.$el);
  },
  beforeDestroy() {
    this.resizeObserver.disconnect();
    this.resizeObserver = null;
  },
  methods: {
    resize() {
      const { width, height } = this.$el.getBoundingClientRect();
      const neededSize = (this.sideCount + 1) * 35;
      const availableSpace = Math.min(width, height);
      const scale = availableSpace / neededSize;
      this.scaleStyle = { scale };
      this.sizeStyle = {
        width: `${neededSize + 10}px`,
        height: `${neededSize + 10}px`,
      };
    },
    hover(i, j) {
      this.activeI = i;
      this.activeJ = j;
    },
    exit() {
      this.activeI = this.selectedI + 1;
      this.activeJ = this.selectedJ + 1;
    },
    toIdx(i, j) {
      return (j - 1) * this.sideCount + (i - 1);
    },
    toValue(i, j) {
      return formatValue(this.value[this.toIdx(i, j)], this.decimals);
    },
    // Shrinks longer labels so a higher decimals setting stays inside the cell.
    valueStyle(i, j) {
      const size = fitFontSize(this.toValue(i, j), LABEL_MAX_SIZE, LABEL_WIDTH);
      return { fontSize: `${size.toFixed(1)}px`, lineHeight: 1 };
    },
    toStyle(i, j) {
      if (i != this.activeI || j != this.activeJ) {
        return {};
      }
      return {
        outline: this.dark ? 'solid 3px white' : 'solid 3px black',
        outlineOffset: '-1px',
        zIndex: 10,
        ...this.activeStyle,
      };
    },
    updateLookupTable() {
      const preset = vtkColorMaps.getPresetByName(this.colorPreset);
      this.lookupTable.applyColorMap(preset);
      this.lookupTable.setMappingRange(this.colorRange[0], this.colorRange[1]);
      this.lookupTable.updateRange();
      if (this.dark) {
        this.lookupTable.setNanColor(30 / 255, 30 / 255, 30 / 255, 1);
      } else {
        this.lookupTable.setNanColor(1, 1, 1, 1);
      }
    },
    updateColors() {
      const colors = [];
      const rgb = [];
      for (let i = 0; i < this.value.length; i++) {
        const v = this.value[i];
        this.lookupTable.getColor(v, rgb);
        colors.push(
          `rgb(${Math.floor(255.0 * rgb[0] + 0.5)}, ${Math.floor(
            255.0 * rgb[1] + 0.5
          )}, ${Math.floor(255.0 * rgb[2] + 0.5)})`
        );
      }

      this.colors = colors;
    },
  },
};
