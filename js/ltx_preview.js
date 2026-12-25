// Live JPEG playback for the LTX Preview Override node (Forge face).
import {createPreviewPanel} from "./ltx_preview_player.js";

const {app} = window.comfyAPI.app;
const {api} = window.comfyAPI.api;
const PREVIEW_NODES = new Set(["LTXPreviewOverride"]);
const THEME = {nodeColor: "#342b63", nodeBgColor: "#221c3f", width: 360};
const panels = new Set();
const owns = (value, root) => value != null && (String(value) === String(root) || String(value).startsWith(String(root) + "."));

function installPanel(node) {
  if (node._ltxPreview) return;
  const panel = createPreviewPanel(); node._ltxPreview = panel;
  panels.add(node);
  const widget = node.addDOMWidget("ltx_preview_ui", "ltx_preview_ui", panel.root, {
    getValue: () => "", setValue: () => {}, getMinHeight: () => 240,
  });
  widget.serialize = false;
  widget.computeLayoutSize = () => ({minHeight: 240, maxHeight: Number.MAX_SAFE_INTEGER, minWidth: 0});
  node.imgs = null; node.imageIndex = null;
  const width = Math.max(node.size[0], THEME.width), height = Math.max(node.size[1], 520, node.computeSize?.()[1] || 0);
  node.size[0] = width; node.size[1] = height; node.setSize?.([width, height]);
  node._widgetSlotsDirty = true; node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "LTXDirector.LTXPreviewOverride",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!PREVIEW_NODES.has(nodeData.name)) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      this.color = THEME.nodeColor; this.bgcolor = THEME.nodeBgColor;
      installPanel(this); return result;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = configured?.apply(this, arguments);
      this.color = THEME.nodeColor; this.bgcolor = THEME.nodeBgColor;
      const minimum = Math.max(520, this.computeSize?.()[1] || 0);
      if (Number.isFinite(minimum) && this.size[1] < minimum) {
        this.size[1] = minimum; this._widgetSlotsDirty = true; this.setDirtyCanvas?.(true, true);
      }
      return result;
    };
    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      this._ltxPreview?.player.dispose(); this._ltxPreview = null; panels.delete(this);
      return removed?.apply(this, arguments);
    };
  },
  async setup() {
    api.addEventListener("ltx_preview", async ({detail = {}}) => {
      const updates = [];
      for (const node of panels) {
        if (!owns(detail.node_id, node.id)) continue;
        node.imgs = null; node.imageIndex = null;
        const update = node._ltxPreview?.player.update(detail);
        if (update) updates.push(update.then(() => node.setDirtyCanvas?.(true, false)));
      }
      await Promise.allSettled(updates);
    });
    api.addEventListener("execution_start", () => {
      for (const node of panels) node._ltxPreview?.player.reset();
    });
    for (const name of ["execution_error", "execution_interrupted", "execution_success"]) {
      api.addEventListener(name, () => {
        const text = name === "execution_success" ? "Render finished" : name === "execution_interrupted" ? "Render interrupted" : "Render failed";
        for (const node of panels) node._ltxPreview?.player.stop(text, {discardPending: name !== "execution_success"});
      });
    }
  },
});
