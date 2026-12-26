"""3D SwinIR: shifted-window transformer image restoration for volumes.

Adapted from https://github.com/JingyunLiang/SwinIR to 3D. Tokens are voxels
(patch size 1), attention runs inside non-overlapping ``(Wd, Wh, Ww)``
windows, and every second block shifts the windows by half a window.

License: Apache-2.0, like the original. Changed from 2D images to 3D volumes.
See THIRD_PARTY_NOTICES.md.
"""

from collections.abc import Callable

import torch
from torch import nn


def _validate_image_size(
    img_size: tuple[int, int, int],
    window_size: tuple[int, int, int],
    model_name: str,
) -> None:
    """Ensure the configured window size is compatible with the input patch."""
    for axis_size, axis_window in zip(img_size, window_size, strict=False):
        if axis_size < axis_window or axis_size % axis_window != 0:
            msg = (
                f"{model_name} requires each spatial dimension to be divisible by "
                f"the window size. Got img_size={img_size} and "
                f"window_size={window_size}."
            )
            raise ValueError(msg)


# -----------------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------------


def get_relative_position_index_3d(window_size: tuple[int, int, int]) -> torch.Tensor:
    """Return the ``(N, N)`` index into the relative-position bias table.

    ``N = Wd * Wh * Ww`` for ``window_size = (Wd, Wh, Ww)``. Entry ``(i, j)``
    encodes the 3D offset between tokens ``i`` and ``j`` of one window.
    """
    wd, wh, ww = window_size
    coords_d = torch.arange(wd)
    coords_h = torch.arange(wh)
    coords_w = torch.arange(ww)
    coords = torch.stack(
        torch.meshgrid([coords_d, coords_h, coords_w], indexing="ij")
    )  # 3, Wd, Wh, Ww
    coords_flatten = torch.flatten(coords, 1)  # 3, Wd*Wh*Ww

    relative_coords = (
        coords_flatten[:, :, None] - coords_flatten[:, None, :]
    )  # 3, Wh*Ww*Wd, Wh*Ww*Wd
    relative_coords = relative_coords.permute(
        1, 2, 0
    ).contiguous()  # Wh*Ww*Wd, Wh*Ww*Wd, 3

    relative_coords[:, :, 0] += wd - 1
    relative_coords[:, :, 1] += wh - 1
    relative_coords[:, :, 2] += ww - 1

    relative_coords[:, :, 0] *= (2 * wh - 1) * (2 * ww - 1)
    relative_coords[:, :, 1] *= 2 * ww - 1

    return relative_coords.sum(-1)  # Wh*Ww*Wd, Wh*Ww*Wd


def window_partition_3d(
    x: torch.Tensor, window_size: tuple[int, int, int]
) -> torch.Tensor:
    """Split ``(B, D, H, W, C)`` into windows ``(num_windows * B, Wd, Wh, Ww, C)``.

    Each spatial size must be divisible by the matching window size.
    """
    b, d, h, w, c = x.shape
    wd, wh, ww = window_size
    x = x.view(b, d // wd, wd, h // wh, wh, w // ww, ww, c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd, wh, ww, c)


def window_reverse_3d(
    windows: torch.Tensor, window_size: tuple[int, int, int], d: int, h: int, w: int
) -> torch.Tensor:
    """Merge windows back into a ``(B, d, h, w, C)`` volume.

    The inverse of :func:`window_partition_3d`; ``d``, ``h`` and ``w`` are the
    spatial sizes of the volume the windows were cut from.
    """
    wd, wh, ww = window_size
    b = int(windows.shape[0] / (d * h * w / wd / wh / ww))
    x = windows.view(b, d // wd, h // wh, w // ww, wd, wh, ww, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, d, h, w, -1)


# -----------------------------------------------------------------------------------
# Model Modules
# -----------------------------------------------------------------------------------


class WindowAttention3D(nn.Module):
    """Multi-head self-attention within one 3D window, with relative-position bias."""

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int, int],
        num_heads: int,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wd, Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # Relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size[0] - 1)
                * (2 * window_size[1] - 1)
                * (2 * window_size[2] - 1),
                num_heads,
            )
        )
        self.register_buffer(
            "relative_position_index", get_relative_position_index_3d(window_size)
        )

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend within windows.

        Args:
            x: Window tokens, shape ``(num_windows * B, N, C)``.
            mask: Shifted-window mask ``(num_windows, N, N)`` with 0 for
                allowed and -100 for blocked pairs, or ``None``.
        """
        b_, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b_, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        assert isinstance(self.relative_position_index, torch.Tensor)
        relative_position_index = torch.flatten(self.relative_position_index).to(
            dtype=torch.long
        )
        relative_position_bias = self.relative_position_bias_table[
            relative_position_index
        ].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        return self.proj_drop(x)


class SwinTransformerBlock3D(nn.Module):
    """One (shifted-)window attention block: norm, attention, norm, MLP, residuals."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int, int] = (2, 7, 7),
        shift_size: tuple[int, int, int] = (0, 0, 0),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention3D(
            dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = nn.Identity()  # Placeholder for DropPath if needed
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

        # Cache for shifted-window attention mask (recomputed when
        # resolution/device changes)
        self._attn_mask = None
        self._attn_mask_resolution = None

    def calculate_mask(
        self, input_resolution: tuple[int, int, int], device: torch.device
    ) -> torch.Tensor | None:
        """Return the shifted-window attention mask, or ``None`` when unshifted.

        The mask stops tokens that the cyclic shift wrapped around the volume
        edge from attending to their new neighbours. It is cached per
        resolution and device.
        """
        d, h, w = input_resolution
        wd, wh, ww = self.window_size
        sd, sh, sw = self.shift_size

        if sd == 0 and sh == 0 and sw == 0:
            return None

        cache_key = (int(d), int(h), int(w), str(device))
        if self._attn_mask is not None and self._attn_mask_resolution == cache_key:
            return self._attn_mask

        img_mask = torch.zeros((1, d, h, w, 1), device=device)

        d_slices = (slice(0, -wd), slice(-wd, -sd), slice(-sd, None))
        h_slices = (slice(0, -wh), slice(-wh, -sh), slice(-sh, None))
        w_slices = (slice(0, -ww), slice(-ww, -sw), slice(-sw, None))

        cnt = 0
        for ds in d_slices:
            for hs in h_slices:
                for ws in w_slices:
                    img_mask[:, ds, hs, ws, :] = cnt
                    cnt += 1

        mask_windows = window_partition_3d(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, wd * wh * ww)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, (-100.0)).masked_fill(
            attn_mask == 0, 0.0
        )

        self._attn_mask = attn_mask
        self._attn_mask_resolution = cache_key
        return attn_mask

    def forward(
        self, x: torch.Tensor, input_resolution: tuple[int, int, int]
    ) -> torch.Tensor:
        """Apply the block to tokens ``(B, D * H * W, C)`` of a ``(D, H, W)`` volume."""
        d, h, w = input_resolution
        b, le, c = x.shape
        assert le == d * h * w, "Input feature size has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(b, d, h, w, c)

        # Cyclic shift
        if (
            self.shift_size[0] != 0
            or self.shift_size[1] != 0
            or self.shift_size[2] != 0
        ):
            shifted_x = torch.roll(
                x,
                shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]),
                dims=(1, 2, 3),
            )
            attn_mask = self.calculate_mask((d, h, w), x.device)
        else:
            shifted_x = x
            attn_mask = None

        # Partition windows
        x_windows = window_partition_3d(
            shifted_x, self.window_size
        )  # nW*B, window_size, C
        x_windows = x_windows.view(
            -1, self.window_size[0] * self.window_size[1] * self.window_size[2], c
        )

        # Attention with shifted-window mask to prevent cyclic wrap attention
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # Merge windows
        attn_windows = attn_windows.view(
            -1, self.window_size[0], self.window_size[1], self.window_size[2], c
        )
        shifted_x = window_reverse_3d(attn_windows, self.window_size, d, h, w)

        # Reverse cyclic shift
        if (
            self.shift_size[0] != 0
            or self.shift_size[1] != 0
            or self.shift_size[2] != 0
        ):
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]),
                dims=(1, 2, 3),
            )
        else:
            x = shifted_x
        x = x.view(b, d * h * w, c)

        # FFN
        x = shortcut + self.drop_path(x)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class RSTB3D(nn.Module):
    """Residual Swin Transformer block: ``depth`` Swin blocks, a closing conv, a skip.

    Blocks alternate between unshifted and half-window-shifted attention.
    ``conv_factory`` replaces the closing 3x3x3 convolution (SwinFIR passes its
    spatial-frequency block).
    """

    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int, int],
        depth: int,
        num_heads: int,
        window_size: tuple[int, int, int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        conv_factory: Callable[[int], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = nn.ModuleList(
            [
                SwinTransformerBlock3D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=(0, 0, 0)
                    if (i % 2 == 0)
                    else (
                        window_size[0] // 2,
                        window_size[1] // 2,
                        window_size[2] // 2,
                    ),
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        # The block closing the residual group: one 3x3x3 conv in SwinIR, a
        # spatial-frequency block in SwinFIR. Built after the transformer blocks
        # so a seeded SwinIR draws its initial weights in the historical order.
        self.conv = (
            conv_factory(dim)
            if conv_factory is not None
            else nn.Conv3d(dim, dim, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map tokens ``(B, D * H * W, C)`` to tokens of the same shape."""
        shortcut = x
        for blk in self.residual_group:
            x = blk(x, self.input_resolution)

        # Reshape for Convolution (B, L, C) -> (B, C, D, H, W)
        b, _seq_len, c = x.shape
        d, h, w = self.input_resolution
        x = x.transpose(1, 2).view(b, c, d, h, w)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)

        return x + shortcut


class SwinIR3D(nn.Module):
    """3D SwinIR: shallow conv, residual Swin groups, conv reconstruction.

    The input spatial size must equal ``img_size``, and each of its axes must be
    divisible by the window size. With ``global_residual`` the network predicts
    a correction that is added to the first ``out_chans`` input channels.
    """

    def __init__(
        self,
        img_size: tuple[int, int, int] = (64, 64, 64),
        patch_size: tuple[int, int, int] = (1, 1, 1),
        in_chans: int = 1,
        out_chans: int = 1,
        embed_dim: int = 96,
        depths: list[int] | None = None,
        num_heads: list[int] | None = None,
        window_size: tuple[int, int, int] = (4, 4, 4),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        patch_norm: bool = True,
        upscale: int = 1,
        img_range: float = 1.0,
        resi_connection: str = "1conv",
        global_residual: bool = False,
    ) -> None:
        super().__init__()
        if depths is None:
            depths = [6, 6, 6, 6]
        if num_heads is None:
            num_heads = [6, 6, 6, 6]

        model_name = type(self).__name__
        if patch_size != (1, 1, 1):
            msg = f"{model_name} currently supports patch_size=(1, 1, 1) only."
            raise ValueError(msg)
        if len(depths) != len(num_heads):
            msg = f"{model_name} requires one num_heads entry per residual stage."
            raise ValueError(msg)
        if any(embed_dim % heads != 0 for heads in num_heads):
            msg = (
                f"{model_name} embed_dim must be divisible by every configured "
                "head count."
            )
            raise ValueError(msg)

        _validate_image_size(img_size, window_size, model_name)
        # The global residual adds the first ``out_chans`` input channels to
        # the reconstruction, so the network predicts a correction to the
        # input. That needs the output on the input grid and at least as many
        # input channels as output channels to add.
        if global_residual and (upscale != 1 or in_chans < out_chans):
            msg = (
                f"{model_name} global_residual needs upscale=1 and "
                f"in_chans >= out_chans, got upscale={upscale}, "
                f"in_chans={in_chans}, out_chans={out_chans}."
            )
            raise ValueError(msg)

        num_in_ch = in_chans
        num_out_ch = out_chans
        self.input_resolution = img_size

        self.img_range = img_range
        self.global_residual = global_residual

        # ------------------------- 1. Shallow Feature Extraction ----------------------
        self.conv_first = nn.Conv3d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2. Deep Feature Extraction -------------------------
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.layers = nn.ModuleList()

        # Calculate resolution (assuming input is fixed size for initialization,
        #  or handled dynamically)
        d_res, h_res, w_res = img_size

        for i_layer in range(self.num_layers):
            layer = RSTB3D(
                dim=embed_dim,
                input_resolution=(d_res, h_res, w_res),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=drop_path_rate,
                norm_layer=norm_layer,
                conv_factory=self._rstb_conv,
            )
            self.layers.append(layer)

        self.norm = norm_layer(embed_dim)

        # ------------------------- 3. Reconstruction -------------------------
        if resi_connection == "1conv":
            self.conv_after_body = nn.Conv3d(embed_dim, embed_dim, 3, 1, 1)

        # Upsampling
        if upscale == 1:
            self.conv_last = nn.Conv3d(embed_dim, num_out_ch, 3, 1, 1)
            self.upsample = nn.Identity()
        else:
            self.conv_last = nn.Conv3d(embed_dim, num_out_ch, 3, 1, 1)
            self.upsample = nn.ConvTranspose3d(
                embed_dim, embed_dim, kernel_size=upscale, stride=upscale
            )

        self.apply(self._init_weights)

    def _rstb_conv(self, dim: int) -> nn.Module:
        """Block closing each RSTB before its residual add.

        SwinIR's single 3x3x3 conv. The one seam ``SwinFIR3D`` overrides.
        """
        return nn.Conv3d(dim, dim, 3, 1, 1)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @staticmethod
    def no_weight_decay() -> set[str]:
        """Parameter names that must never be weight-decayed.

        The relative-position bias is a 2-D learned lookup table, so the
        dimensionality rule in ``core.optimizers.split_decay_groups`` would
        mistake it for a weight matrix. It is an additive bias on attention
        logits: decaying it toward zero erases the window's positional
        structure rather than reducing model complexity. Naming it here is
        the timm/Swin convention, read back by ``declared_no_decay``.
        """
        return {"relative_position_bias_table"}

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the optional token LayerNorm to a ``(B, C, D, H, W)`` feature map."""
        b, c, d, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # B, D*H*W, C
        if self.patch_norm:
            x = self.norm(x)
        return x.transpose(1, 2).view(b, c, d, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_chans, D, H, W)`` to ``(B, out_chans, D, H, W)``.

        Raises:
            ValueError: If the spatial size differs from ``img_size``.
        """
        if x.shape[2:] != self.input_resolution:
            msg = (
                f"{type(self).__name__} received an input shape that does not match "
                f"the configured img_size. Expected {self.input_resolution}, "
                f"got {x.shape[2:]}."
            )
            raise ValueError(msg)

        inputs = x
        if self.img_range != 1:
            x = x * self.img_range

        x_first = self.conv_first(x)

        # Deep Feature Extraction
        res = x_first.flatten(2).transpose(1, 2)  # B, L, C
        for layer in self.layers:
            res = layer(res)

        res = self.forward_features(
            res.transpose(1, 2).view(
                x.shape[0], self.embed_dim, x.shape[2], x.shape[3], x.shape[4]
            )
        )
        res = self.conv_after_body(res)
        res = res + x_first

        # Reconstruction
        if not isinstance(self.upsample, nn.Identity):
            res = self.upsample(res)

        x = self.conv_last(res)

        if self.img_range != 1:
            x = x / self.img_range

        if self.global_residual:
            x = x + inputs[:, : x.shape[1]]

        return x

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
