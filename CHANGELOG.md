## 2.1.2

Node category renamed `WhatDreamsCost` → `LTX Director` on all nodes (leftover
from the upstream fork). Includes the 2.1.1 preview fix: `LTXPreviewOverride`
accepts any `taeltx*` file (2.x / 2.5) from `vae_approx` when its VAE input is
left unconnected.


## 2.1.0

**LTX Live Preview node** — `LTXPreviewOverride` attaches to the model before
the sampler and renders the full shot in an in-node player while denoising
replaces `ModelPreviewOverrideKJ`. Attach a `taeltx_2` VAE (auto-loaded from
`vae_approx` when the input is left unconnected) for true-colour TAEHV decode,
or run with no VAE at all for a zero-setup Latent2RGB preview. `source_fps`
sets the clip frame rate so playback keeps the shot's real duration;
`preview_fps`, `max_resolution`, `every_n_steps` and `max_preview_overhead`
bound the preview's cost. LTX keyframe-conditioning tokens are excluded
from the preview strip.


## 2.0.5

**In-node QwenVL prompt enhance** — the director can rewrite each segment's
prompt with a local GGUF chat model (llama-cpp) before relay, no external
service needed. The enhancer model and preset are catalog dropdowns: GGUF
files are listed from disk and missing ones auto-download from Hugging Face.

**Enhancer output hardened** — thinking blocks (`</think>`) are stripped from
GGUF replies, `/no_think` is sent up front, the model's part count is regrouped
back to the segment count when it over-splits, and prompts are read from the
main-track segments so stale caches cannot leak in.

**Widget order preserved** — enhance inputs moved to the end of the node so
workflows saved before the feature keep their widget values.

## 2.0.4

Reference Sheet/Ingredients IC-LoRA support, optimizations, bug fixes and
improvements.
