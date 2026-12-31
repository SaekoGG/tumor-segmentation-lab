"""
model.py

Lightweight U-Net models for binary segmentation (tumor/background).
The original architecture retains four encoder/decoder levels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two successive 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetLite(nn.Module):
    """
    Four-level U-Net encoder/decoder.
    base_channels controls network width (default: 16).
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 16, dropout: float = 0.0):
        super().__init__()
        c = base_channels

        # Encoder
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.enc4 = DoubleConv(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(c * 8, c * 16)
        self.dropout = nn.Dropout2d(dropout)

        # Decoder
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder features are retained for skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.dropout(self.bottleneck(self.pool(e4)))

        # Decoder with concatenated skip connections
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out_conv(d1)  # Logits only; sigmoid is applied outside the model.



class UNetPlusPlus(nn.Module):
    """Compact U-Net++ with nested, dense skip pathways and one output head.

    This implements the nested decoder, without the optional deep-supervision
    heads, so it uses the same binary loss and output interface as U-Net Lite.
    """
    def __init__(self, base_channels=16, dropout=0.0):
        super().__init__()
        widths = [base_channels * 2**i for i in range(5)]
        self.pool = nn.MaxPool2d(2)
        self.encoder = nn.ModuleList([
            DoubleConv(1 if i == 0 else widths[i-1], c)
            for i, c in enumerate(widths)
        ])
        self.dropout = nn.Dropout2d(dropout)
        self.decoder = nn.ModuleDict()
        for column in range(1, 5):
            for row in range(5-column):
                self.decoder[f"{row}_{column}"] = DoubleConv(
                    column * widths[row] + widths[row+1], widths[row]
                )
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)

    def forward(self, x):
        nodes = {}
        for row, encoder in enumerate(self.encoder):
            x = encoder(x if row == 0 else self.pool(x))
            if row == 4:
                x = self.dropout(x)
            nodes[row, 0] = x
        for column in range(1, 5):
            for row in range(5-column):
                lateral = [nodes[row, previous] for previous in range(column)]
                up = F.interpolate(
                    nodes[row+1, column-1], size=lateral[0].shape[-2:],
                    mode="bilinear", align_corners=False
                )
                nodes[row, column] = self.decoder[f"{row}_{column}"](
                    torch.cat([*lateral, up], dim=1)
                )
        return self.head(nodes[0, 4])


class AttentionGate(nn.Module):
    """Additive spatial attention conditioned on decoder and encoder features."""
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.skip_projection = nn.Conv2d(channels, hidden_channels, 1)
        self.gate_projection = nn.Conv2d(channels, hidden_channels, 1)
        self.score = nn.Conv2d(hidden_channels, 1, 1)

    def forward(self, skip, gate):
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear",
                                 align_corners=False)
        alpha = torch.sigmoid(self.score(F.relu(
            self.skip_projection(skip) + self.gate_projection(gate)
        )))
        return skip * alpha


class AttentionUNet(UNetLite):
    """U-Net with additive attention gates on the four skip connections."""
    def __init__(self, base_channels=16, dropout=0.0):
        super().__init__(base_channels=base_channels, dropout=dropout)
        c = base_channels
        self.att4 = AttentionGate(c*8, c*4)
        self.att3 = AttentionGate(c*4, c*2)
        self.att2 = AttentionGate(c*2, c)
        self.att1 = AttentionGate(c, max(c//2, 1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.dropout(self.bottleneck(self.pool(e4)))
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.att4(e4, d4)], 1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.att3(e3, d3)], 1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.att2(e2, d2)], 1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.att1(e1, d1)], 1))
        return self.out_conv(d1)


class TransUNet(UNetLite):
    """Lightweight TransUNet-style CNN/Transformer hybrid, trained from scratch.

    CNN features at 1/16 input resolution become tokens with learnable 2D
    positional embeddings. A small Transformer processes global context;
    a U-Net decoder restores spatial detail through skip connections.
    This is not the original paper's ResNet/ViT-B architecture or checkpoint.
    """
    def __init__(self, base_channels=16, dropout=0.0):
        super().__init__(base_channels=base_channels, dropout=dropout)
        channels = base_channels * 16
        dim = 128
        self.token_projection = nn.Conv2d(channels, dim, 1)
        self.position_grid = nn.Parameter(torch.zeros(1, dim, 16, 16))
        nn.init.trunc_normal_(self.position_grid, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim*4,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=2, norm=nn.LayerNorm(dim),
            enable_nested_tensor=False
        )
        self.feature_projection = nn.Conv2d(dim, channels, 1)
        # Reinitialize the cloned transformer matrix weights independently.
        for block in self.transformer.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def contextualize(self, x):
        feature = self.token_projection(x)
        batch, channels, height, width = feature.shape
        position = F.interpolate(
            self.position_grid, size=(height, width),
            mode="bilinear", align_corners=False
        ).to(dtype=feature.dtype)
        tokens = (feature + position).flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens)
        feature = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        return x + self.feature_projection(feature)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.contextualize(self.dropout(self.bottleneck(self.pool(e4))))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)


MODEL_NAMES = ("unet-lite", "unet-wide", "unet-resnet18", "unet-plusplus",
               "attention-unet", "transunet")
# Keep the original three widths unchanged for V1/V2 checkpoint compatibility.
BASE_CHANNELS = {
    "unet-lite": 16, "unet-wide": 32, "unet-resnet18": None,
    "unet-plusplus": 16, "attention-unet": 16, "transunet": 16,
}


def create_model(name, *, dropout=0.0, base_channels=None, pretrained=False):
    """Build the checkpoint architecture without downloading weights during inference."""
    if pretrained and name != "unet-resnet18":
        raise ValueError("ImageNet initialization is only supported by unet-resnet18.")
    variants = {"unet-plusplus": UNetPlusPlus, "attention-unet": AttentionUNet,
                "transunet": TransUNet}
    if name in variants:
        return variants[name](base_channels=base_channels or BASE_CHANNELS[name],
                              dropout=dropout)
    if name in ("unet-lite", "unet-wide"):
        width = base_channels or (16 if name == "unet-lite" else 32)
        return UNetLite(base_channels=width, dropout=dropout)
    if name == "unet-resnet18":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise RuntimeError("Install segmentation-models-pytorch to use ResNet18.") from exc
        net = smp.Unet(encoder_name="resnet18",
                       encoder_weights="imagenet" if pretrained else None,
                       in_channels=1, classes=1, activation=None)
        # Channel dropout on the deepest features during training only.
        # The hook preserves the original state_dict keys.
        if dropout:
            layer = nn.Dropout2d(dropout)
            def dropout_features(module, inputs, features):
                layer.train(module.training)
                features = list(features)
                features[-1] = layer(features[-1])
                return features
            net.encoder.register_forward_hook(dropout_features)
        return net
    raise ValueError(f"Unknown model: {name}")
