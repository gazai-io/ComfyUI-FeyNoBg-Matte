# Copyright 2026 Feyn
# SPDX-License-Identifier: Apache-2.0
# Adapted from feyninc/nobg 0.3.1 for ComfyUI inference. This version removes
# training and Hub helpers and uses PyTorch for deformable convolution and
# image preprocessing. See LICENSE-BiRefNet for the upstream license.

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import SwinConfig
from transformers.models.swin.modeling_swin import SwinBackbone


@dataclass
class BiRefNetConfig:
    """Configuration for BiRefNet (Bilateral Reference Network) with Swin backbone."""

    image_size: int = 1024
    patch_size: int = 4
    embed_dim: int = 192
    num_layers: int = 4
    depths: list[int] = field(default_factory=lambda: [2, 2, 18, 2])
    num_heads: list[int] = field(default_factory=lambda: [6, 12, 24, 48])
    window_size: int = 12
    mlp_ratio: float = 4.0
    drop_path_rate: float = 0.2
    dec_channels_inter: int = 64
    use_multi_scale_input: bool = True
    use_gradient_attention: bool = True
    use_image_patch_injection: bool = True
    # Metadata present in the published FeyNobg config.
    nobg_version: str | None = None

    def __post_init__(self):
        if len(self.depths) != self.num_layers:
            raise ValueError(
                f"depths has {len(self.depths)} entries but num_layers={self.num_layers}"
            )
        if len(self.num_heads) != self.num_layers:
            raise ValueError(
                f"num_heads has {len(self.num_heads)} entries but num_layers={self.num_layers}"
            )


def _deform_conv2d(image, offset, mask, weight, bias, stride, padding):
    """Apply a modulated deformable convolution with one offset group."""
    batch, channels, height, width = image.shape
    kernel_h, kernel_w = weight.shape[-2:]
    out_h, out_w = offset.shape[-2:]
    taps = kernel_h * kernel_w
    positions = out_h * out_w
    # Widen bfloat16 coordinates so subpixel offsets survive at large indices.
    sample_dtype = torch.float32 if image.dtype == torch.bfloat16 else image.dtype
    offset = offset.reshape(batch, taps, 2, positions)
    mask = mask.reshape(batch, taps, positions)
    # A zero border lets all out-of-bounds samples share the same gather path.
    padded = F.pad(image, (1, 1, 1, 1)).flatten(2)
    kernel = torch.arange(taps, device=image.device).unsqueeze(1)
    kernel_y, kernel_x = kernel // kernel_w, kernel % kernel_w
    weight = weight.flatten(1)

    def gather(y, x):
        index = (y.clamp(-1, height) + 1) * (width + 2) + x.clamp(-1, width) + 1
        index = index.reshape(batch, 1, -1).expand(-1, channels, -1)
        return padded.gather(2, index).reshape(batch, channels, taps, -1)

    # Bound the size of the sampled columns at the high-resolution decoder stages.
    chunk_size = max(1, 8_388_608 // (batch * channels * taps))
    output = []
    for start in range(0, positions, chunk_size):
        stop = min(start + chunk_size, positions)
        pixel = torch.arange(start, stop, device=image.device)
        base_y = pixel // out_w * stride[0] - padding[0] + kernel_y
        base_x = pixel % out_w * stride[1] - padding[1] + kernel_x
        y = base_y.to(sample_dtype) + offset[:, :, 0, start:stop]
        x = base_x.to(sample_dtype) + offset[:, :, 1, start:stop]

        y_floor, x_floor = y.floor(), x.floor()
        y_frac, x_frac = (y - y_floor).unsqueeze(1), (x - x_floor).unsqueeze(1)
        y_low, x_low = y_floor.long(), x_floor.long()
        y_high, x_high = y_low + 1, x_low + 1
        y_rem, x_rem = 1 - y_frac, 1 - x_frac
        samples = (
            (y_rem * x_rem) * gather(y_low, x_low)
            + (y_rem * x_frac) * gather(y_low, x_high)
            + (y_frac * x_rem) * gather(y_high, x_low)
            + (y_frac * x_frac) * gather(y_high, x_high)
        )
        columns = (samples * mask[:, None, :, start:stop]).to(image.dtype).flatten(1, 2)
        output.append(weight @ columns)

    output = torch.cat(output, dim=-1).reshape(batch, weight.shape[0], out_h, out_w)
    if bias is not None:
        output = output + bias.view(1, -1, 1, 1)
    return output


class DeformableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        ks = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = (padding, padding)

        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * ks[0] * ks[1],
            kernel_size=ks,
            stride=stride,
            padding=padding,
            bias=True,
        )
        nn.init.constant_(self.offset_conv.weight, 0.0)
        assert self.offset_conv.bias is not None
        nn.init.constant_(self.offset_conv.bias, 0.0)

        self.modulator_conv = nn.Conv2d(
            in_channels,
            1 * ks[0] * ks[1],
            kernel_size=ks,
            stride=stride,
            padding=padding,
            bias=True,
        )
        nn.init.constant_(self.modulator_conv.weight, 0.0)
        assert self.modulator_conv.bias is not None
        nn.init.constant_(self.modulator_conv.bias, 0.0)

        self.regular_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ks,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x):
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return _deform_conv2d(
            x,
            offset,
            modulator,
            self.regular_conv.weight,
            self.regular_conv.bias,
            self.stride,
            self.padding,
        )


class _ASPPModuleDeformable(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, padding):
        super().__init__()
        self.atrous_conv = DeformableConv2d(
            in_channels,
            planes,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.atrous_conv(x)
        x = self.bn(x)
        return self.relu(x)


class ASPPDeformable(nn.Module):
    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        inter_channels = 256
        parallel_block_sizes = [1, 3, 7]

        self.aspp1 = _ASPPModuleDeformable(in_channels, inter_channels, 1, padding=0)
        self.aspp_deforms = nn.ModuleList(
            [
                _ASPPModuleDeformable(
                    in_channels, inter_channels, conv_size, padding=conv_size // 2
                )
                for conv_size in parallel_block_sizes
            ]
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, inter_channels, 1, stride=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(
            inter_channels * (2 + len(self.aspp_deforms)), out_channels, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x1 = self.aspp1(x)
        x_aspp_deforms = [aspp_deform(x) for aspp_deform in self.aspp_deforms]
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x1.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat((x1, *x_aspp_deforms, x5), dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return self.dropout(x)


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = ASPPDeformable(in_channels=inter_channels)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.bn_in = nn.BatchNorm2d(inter_channels)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.bn_in(x)
        x = self.relu_in(x)
        x = self.dec_att(x)
        x = self.conv_out(x)
        x = self.bn_out(x)
        return x


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


class SimpleConvs(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(self.conv1(x))


def image2patches(image, patch_ref):
    grid_h = image.shape[-2] // patch_ref.shape[-2]
    grid_w = image.shape[-1] // patch_ref.shape[-1]
    B, C, H, W = image.shape
    h = H // grid_h
    w = W // grid_w
    x = image.view(B, C, grid_h, h, grid_w, w)
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
    x = x.view(B, C * grid_h * grid_w, h, w)
    return x


class Decoder(nn.Module):
    """Generic BiRefNet decoder over `num_layers` stages.

    `channels` is deep-to-shallow: channels[0] is the (squeezed) deepest
    feature width, channels[-1] the shallowest. Stage i of the loop consumes
    channels[i] (+ optional image-patch injection) and produces channels[i+1],
    except the last stage which produces channels[-1] // 2.
    """

    def __init__(self, channels: list[int], config: BiRefNetConfig):
        super().__init__()
        inter = config.dec_channels_inter
        n = config.num_layers
        self.num_layers = n
        self.use_gradient_attention = config.use_gradient_attention
        self.use_image_patch_injection = config.use_image_patch_injection

        # Injection output widths: stages 0 and 1 use channels[0] // 8; stage
        # j >= 2 uses channels[j - 1] // 8; the final full-resolution injection
        # uses channels[-1] // 8.
        ipt_out = [channels[0] // 8] + [
            channels[max(j - 1, 0)] // 8 for j in range(1, n)
        ]
        ipt_out.append(channels[-1] // 8)

        if config.use_image_patch_injection:
            # image2patches gives 3 * grid^2 channels; the grid at stage j is
            # patch_size * 2**(n - 1 - j), and 1 at full resolution.
            ipt_in = [
                3 * (config.patch_size * 2 ** (n - 1 - j)) ** 2 for j in range(n)
            ] + [3]
            self.ipt_blks = nn.ModuleList(
                [
                    SimpleConvs(ipt_in[j], ipt_out[j], inter_channels=inter)
                    for j in range(n + 1)
                ]
            )

        dec_in = [channels[i] + ipt_out[i] for i in range(n)]
        dec_out = [channels[i + 1] for i in range(n - 1)] + [channels[-1] // 2]
        self.decoder_blocks = nn.ModuleList(
            [BasicDecBlk(dec_in[i], dec_out[i], inter) for i in range(n)]
        )

        self.lateral_blocks = nn.ModuleList(
            [BasicLatBlk(channels[i + 1], channels[i + 1]) for i in range(n - 1)]
        )

        self.conv_ms_spvn = nn.ModuleList(
            [nn.Conv2d(channels[i + 1], 1, 1, 1, 0) for i in range(n - 1)]
        )

        if config.use_gradient_attention:
            _N = 16
            self.gdt_convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(channels[i + 1], _N, 3, 1, 1),
                        nn.BatchNorm2d(_N),
                        nn.ReLU(inplace=True),
                    )
                    for i in range(n - 1)
                ]
            )
            self.gdt_convs_pred = nn.ModuleList(
                [nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0)) for _ in range(n - 1)]
            )
            self.gdt_convs_attn = nn.ModuleList(
                [nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0)) for _ in range(n - 1)]
            )

        self.conv_out1 = nn.Sequential(
            nn.Conv2d(channels[-1] // 2 + channels[-1] // 8, 1, 1, 1, 0)
        )

    def _inject(self, image, p, blk, size):
        patches = image2patches(image, patch_ref=p)
        patches = F.interpolate(patches, size=size, mode="bilinear", align_corners=True)
        return torch.cat((p, blk(patches)), 1)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        image = features[0]
        feats = features[1:]  # shallow -> deep, length num_layers
        n = self.num_layers
        p = feats[-1]  # deepest (already squeezed)
        outs = []

        for i in range(n - 1):
            if self.use_image_patch_injection:
                p = self._inject(image, p, self.ipt_blks[i], p.shape[2:])
            p = self.decoder_blocks[i](p)
            if self.use_gradient_attention:
                p_gdt = self.gdt_convs[i](p)
                gdt_attn = self.gdt_convs_attn[i](p_gdt).sigmoid()
                p = p * gdt_attn
            outs.append(self.conv_ms_spvn[i](p))
            skip = feats[n - 2 - i]
            p = F.interpolate(
                p, size=skip.shape[2:], mode="bilinear", align_corners=True
            )
            p = p + self.lateral_blocks[i](skip)

        if self.use_image_patch_injection:
            p = self._inject(image, p, self.ipt_blks[n - 1], p.shape[2:])
        p = self.decoder_blocks[n - 1](p)
        p = F.interpolate(p, size=image.shape[2:], mode="bilinear", align_corners=True)
        if self.use_image_patch_injection:
            p = self._inject(image, p, self.ipt_blks[n], image.shape[2:])
        outs.append(self.conv_out1(p))
        return outs



class BiRefNet(nn.Module):
    """Bilateral Reference Network for high-resolution dichotomous image segmentation."""

    def __init__(self, config: BiRefNetConfig | None = None):
        super().__init__()
        self.config = config or BiRefNetConfig()

        swin_config = SwinConfig(
            image_size=self.config.image_size,
            patch_size=self.config.patch_size,
            embed_dim=self.config.embed_dim,
            depths=self.config.depths,
            num_heads=self.config.num_heads,
            window_size=self.config.window_size,
            mlp_ratio=self.config.mlp_ratio,
            drop_path_rate=self.config.drop_path_rate,
            out_features=[f"stage{i + 1}" for i in range(self.config.num_layers)],
        )
        self.bb = SwinBackbone(swin_config)

        base_channels = [
            self.config.embed_dim * (2**i) for i in range(self.config.num_layers)
        ]

        if self.config.use_multi_scale_input:
            channels = [c * 2 for c in base_channels]
        else:
            channels = base_channels

        # channels = [C1 .. Cn] shallow->deep; the decoder expects deep->shallow
        dec_channels = list(reversed(channels))

        # Squeeze module: deepest feature with all shallower features
        # downsampled and concatenated onto it.
        squeeze_in = channels[-1] + sum(channels[:-1])
        self.squeeze_module = nn.Sequential(
            BasicDecBlk(squeeze_in, dec_channels[0], self.config.dec_channels_inter)
        )

        self.decoder = Decoder(dec_channels, self.config)

    def forward(
        self, pixel_values: torch.Tensor
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        x = pixel_values
        feats = list(self.bb(x).feature_maps)

        if self.config.use_multi_scale_input:
            _, _, H, W = x.shape
            x_half = F.interpolate(
                x, size=(H // 2, W // 2), mode="bilinear", align_corners=True
            )
            feats_half = self.bb(x_half).feature_maps
            feats = [
                torch.cat(
                    [
                        f,
                        F.interpolate(
                            fh, size=f.shape[2:], mode="bilinear", align_corners=True
                        ),
                    ],
                    dim=1,
                )
                for f, fh in zip(feats, feats_half)
            ]

        # Context aggregation: all shallower features downsampled onto the deepest
        deepest = feats[-1]
        context = torch.cat(
            [
                F.interpolate(
                    f, size=deepest.shape[2:], mode="bilinear", align_corners=True
                )
                for f in feats[:-1]
            ]
            + [deepest],
            dim=1,
        )
        feats[-1] = self.squeeze_module(context)

        scaled_preds = self.decoder([pixel_values, *feats])
        return {"logits": scaled_preds[-1], "intermediate_logits": scaled_preds[:-1]}


class BiRefNetImageProcessor:
    """Prepare PIL images for BiRefNet and resize the predicted alpha mattes."""

    def __init__(
        self,
        *,
        size=None,
        resample=Image.Resampling.BILINEAR,
        do_convert_rgb=True,
        do_resize=True,
        do_rescale=True,
        rescale_factor=1 / 255,
        do_normalize=True,
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        image_processor_type=None,
    ):
        self.size = (size["height"], size["width"]) if size is not None else (1024, 1024)
        self.resample = Image.Resampling(resample)
        self.do_convert_rgb = do_convert_rgb
        self.do_resize = do_resize
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor
        self.do_normalize = do_normalize
        self.image_mean = image_mean
        self.image_std = image_std

    def _resize(self, pixels):
        if pixels.shape[-2:] == self.size:
            return pixels
        if self.resample == Image.Resampling.NEAREST:
            return F.interpolate(pixels, size=self.size, mode="nearest")
        mode = "bilinear" if self.resample == Image.Resampling.BILINEAR else "bicubic"
        # Match the reference CPU resize, including its uint8 rounding path.
        if mode == "bilinear" and "AVX2" not in torch.backends.cpu.get_cpu_capability():
            resized = F.interpolate(
                pixels.float(), size=self.size, mode=mode, align_corners=False, antialias=True
            )
            return resized.round_().to(pixels.dtype)
        return F.interpolate(pixels, size=self.size, mode=mode, align_corners=False, antialias=True)

    def __call__(self, images, *, return_tensors=None):
        if isinstance(images, Image.Image):
            images = [images]
        pixel_values = []
        for image in images:
            if self.do_convert_rgb:
                image = image.convert("RGB")
            pixels = torch.from_numpy(np.array(image))
            pixels = pixels.unsqueeze(0) if pixels.ndim == 2 else pixels.permute(2, 0, 1)
            pixels = pixels.contiguous().unsqueeze(0)
            if self.do_resize:
                pixels = self._resize(pixels)
            if self.do_normalize:
                mean = torch.as_tensor(self.image_mean).reshape(-1, 1, 1)
                std = torch.as_tensor(self.image_std).reshape(-1, 1, 1)
                if self.do_rescale:
                    # The reference fuses rescaling into normalization.
                    mean = mean * (1 / self.rescale_factor)
                    std = std * (1 / self.rescale_factor)
                pixels = (pixels.float() - mean.float()) / std.float()
            elif self.do_rescale:
                pixels = pixels * self.rescale_factor
            pixel_values.append(pixels[0])
        if return_tensors == "pt":
            pixel_values = torch.stack(pixel_values)
        elif return_tensors is not None:
            raise ValueError(f"Unsupported tensor format: {return_tensors}")
        return {"pixel_values": pixel_values}

    def post_process_alpha_matting(self, outputs, target_sizes=None):
        """Return one (height, width) alpha tensor per image."""
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        if target_sizes is not None and len(logits) != len(target_sizes):
            raise ValueError(
                f"Got {len(target_sizes)} target sizes for a batch of {len(logits)} images"
            )
        probs = logits.sigmoid()
        if target_sizes is None:
            return list(probs[:, 0])
        return [
            F.interpolate(alpha.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0, 0]
            for alpha, size in zip(probs, target_sizes)
        ]
