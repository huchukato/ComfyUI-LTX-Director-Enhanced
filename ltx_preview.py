"""LTX live preview: TAEHV decode when available, Latent2RGB factors otherwise."""

import logging

import comfy.patcher_extension
import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .ltx_preview_runtime import PreviewOptions, OuterSamplePreview, require_taeltx

WRAPPER_KEY = "ltx_preview"
log = logging.getLogger(__name__)
_DEFAULT_TAELTX = None


def _load_default_taeltx():
    global _DEFAULT_TAELTX
    if _DEFAULT_TAELTX is not None:
        return _DEFAULT_TAELTX
    name = next((fn for fn in folder_paths.get_filename_list("vae_approx") if fn.lower().startswith("taeltx")), None)
    path = folder_paths.get_full_path("vae_approx", name) if name else None
    if not path:
        return None
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    _DEFAULT_TAELTX = vae
    return vae


def _resolve_vae(vae):
    if vae is not None:
        try:
            return require_taeltx(vae)
        except ValueError:
            fallback = _load_default_taeltx()
            if fallback is not None:
                log.warning("[LTXDirector] Connected preview VAE is not the LTX-2 TAEHV; using taeltx_2 from vae_approx.")
                return fallback
            raise
    return _load_default_taeltx()


class LTXPreviewOverride(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LTXPreviewOverride",
            display_name="LTX Live Preview",
            category="WhatDreamsCost",
            description=(
                "Live preview of the full LTX shot while sampling, rendered in this node. "
                "Attach a taeltx_2 VAE for true-colour decode; left unconnected it is auto-loaded "
                "from vae_approx, or falls back to Latent2RGB factors."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae", optional=True,
                             tooltip="Optional. An LTX-2 TAEHV (taeltx_2) from vae_approx gives "
                                     "true-colour previews; without it the preview uses Latent2RGB factors."),
                io.Float.Input("source_fps", default=25.0, min=1.0, max=120.0, step=0.5,
                               tooltip="Frame rate of the generated clip — playback keeps the shot's real duration."),
                io.Float.Input("preview_fps", default=24.0, min=1.0, max=60.0, step=1.0,
                               tooltip="Display cadence. Lower values send fewer frames and cost less."),
                io.Int.Input("max_resolution", default=768, min=128, max=2048, step=32,
                             tooltip="Maximum preview long edge. TAEHV decodes real image detail; "
                                     "larger values cost more time and memory."),
                io.Int.Input("jpeg_quality", default=90, min=50, max=100, step=1),
                io.Int.Input("every_n_steps", default=1, min=1, max=50, step=1,
                             tooltip="Minimum sampler step interval between preview requests."),
                io.Int.Input("max_preview_overhead", default=25, min=0, max=100, step=5,
                             tooltip="Preview work limit in percent; 0 allows continuous "
                                     "updates. Playback continues independently of updates."),
                io.Boolean.Input("suppress_default_preview", default=True,
                                 tooltip="Hide the sampler's single-frame preview while this node runs."),
            ],
            outputs=[io.Model.Output()],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
        )

    @classmethod
    def execute(cls, model, vae=None, **values) -> io.NodeOutput:
        resolved = _resolve_vae(vae)
        hidden = cls.hidden
        node_id = str(hidden.unique_id)
        if hidden.dynprompt is not None:
            node_id = str(hidden.dynprompt.get_display_node_id(node_id))
        options = PreviewOptions.from_values(values)
        cloned = model.clone()
        wrappers = cloned.model_options.setdefault("transformer_options", {}).setdefault("wrappers", {})
        # A second Preview node replaces this package's wrapper rather than decoding twice.
        wrappers.setdefault(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, {}).pop(WRAPPER_KEY, None)
        comfy.patcher_extension.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY,
            OuterSamplePreview(node_id, options, resolved), cloned.model_options, is_model_options=True)
        return io.NodeOutput(cloned)
