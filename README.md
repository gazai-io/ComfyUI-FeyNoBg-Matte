# ComfyUI-FeyNoBg-Matte

FeyNoBg Matte is a ComfyUI node under **image/matting**. It takes an RGB or RGBA image batch and returns the original RGB with a soft alpha channel and a separate mask.

## Install

From your ComfyUI directory, clone the node and install its dependencies with the Python environment that runs ComfyUI. The node includes BiRefNet inference and supports the Swin checkpoint layouts in Transformers 5.5.4 and 5.9.

```sh
git clone https://github.com/gazai-io/ComfyUI-FeyNoBg-Matte.git custom_nodes/ComfyUI-FeyNoBg-Matte
python -m pip install -r custom_nodes/ComfyUI-FeyNoBg-Matte/requirements.txt
```

Place `FeyNobg.safetensors`, `config.json`, and `preprocessor_config.json` together in `models/RMBG/FeyNoBg/`, then restart ComfyUI. The node also checks `/runpod-volume/models/RMBG/FeyNoBg` and registered `RMBG` or `rmbg` model paths. Set `FEYNOBG_ALLOW_HF_DOWNLOAD=1` before starting ComfyUI to enable downloads when local model files are missing. [Model files at the pinned revision](https://huggingface.co/1038lab/FeyNobg/tree/59dd27c65909b7dcc2de8c3239712b0b997c3e41)

## Modes

| Mode | Behavior |
| --- | --- |
| `halves` (default) | Processes the top and bottom halves separately and joins their mattes. Requires at least two image rows. |
| `tiles_v2` | Processes overlapping 1024×1024 tiles with a stride of 896 pixels and averages alpha in the overlaps. If the shorter side is below 1024 pixels, it scales the image up for tiling and restores the matte to the original dimensions. |
| `full` | Processes each image in one pass. |

## Tests

Run `python -m unittest discover -s tests -v` from the repository root. Set `FEYNOBG_TEST_MODEL_DIR` to a directory containing the pinned model files to include the checkpoint schema test.

## Source and license

Extracted from `gazai-io/runpod-worker-comfy` release `3.6.32-gazai-cuda128-huggingface`. The standalone repository carries the source repository's [AGPL-3.0 license](LICENSE). The test path was adapted for this repository. [Worker source at extraction](https://github.com/gazai-io/runpod-worker-comfy/tree/ac332cff7e0f78aec962ff40b0e8af12d4721f7c/custom_nodes/ComfyUI-FeyNoBg-Matte)

The included BiRefNet inference code is adapted from Feyn's Apache-2.0 implementation. [Upstream release 0.3.1](https://pypi.org/project/nobg/0.3.1/) · [BiRefNet license](LICENSE-BiRefNet) · [BiRefNet paper](https://arxiv.org/abs/2401.03407)
