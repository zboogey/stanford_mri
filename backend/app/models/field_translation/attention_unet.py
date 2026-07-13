"""
attention_unet.py — Field-conditioned Attention U-Net for multi-field MRI synthesis

Core components:
  - Encoder: scratch ConvBlock stack OR pretrained ResNet-18 backbone (imagenet / medicalnet)
  - Field Token: learned embedding per field (3T / 7T / 11.7T), injected via FiLM
  - Decoder: U-Net upsampling with Attention Gates on skip connections
  - Returns intermediate feature maps (for anatomy-preservation / perceptual losses)

Field tokens:  0 = 3T,  1 = 7T,  2 = 11.7T

Ablation grid (set in config or pass pretrained_encoder=...):
  "none"       — random init from scratch (fastest, lowest param count)
  "imagenet"   — ResNet-18 ImageNet weights adapted to 1-channel input
  "medicalnet" — ResNet-18 MedicalNet weights (place ckpt at checkpoints/medicalnet_resnet18.pth)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal, List


# ─────────────────────────────────────────────
# 1. FiLM conditioning block
# ─────────────────────────────────────────────

class FiLM(nn.Module):
    """Feature-wise Linear Modulation: out = (1 + gamma) * x + beta"""

    def __init__(self, token_dim: int, num_channels: int):
        super().__init__()
        self.proj = nn.Linear(token_dim, num_channels * 2)

    def forward(self, x: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W),  token: (B, token_dim)
        gb = self.proj(token)                        # (B, 2C)
        gamma, beta = gb.chunk(2, dim=-1)            # (B, C) each
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta


# ─────────────────────────────────────────────
# 2. Field Token embedding
# ─────────────────────────────────────────────

class FieldToken(nn.Module):
    """
    Encodes both source and target field, so the model knows
    the translation direction (3T->7T vs 7T->3T vs 3T->11.7T).
    """
    NUM_FIELDS = 3  # 0=3T, 1=7T, 2=11.7T

    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(self.NUM_FIELDS, embed_dim)

    def forward(self, field_in: torch.Tensor, field_out: torch.Tensor) -> torch.Tensor:
        # (B,) -> (B, 2*embed_dim)
        return torch.cat([self.embedding(field_in), self.embedding(field_out)], dim=-1)

    @property
    def token_dim(self) -> int:
        return self.embed_dim * 2


# ─────────────────────────────────────────────
# 3. Scratch encoder building blocks
# ─────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv → GroupNorm → FiLM → ReLU, ×2"""

    def __init__(self, in_ch: int, out_ch: int, token_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.film1 = FiLM(token_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.film2 = FiLM(token_dim, out_ch)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        x = self.act(self.film1(self.norm1(self.conv1(x)), token))
        x = self.act(self.film2(self.norm2(self.conv2(x)), token))
        return x


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, token_dim):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch, token_dim)

    def forward(self, x, token):
        return self.conv(self.pool(x), token)


# ─────────────────────────────────────────────
# 4. Pretrained ResNet-18 encoder backbone
# ─────────────────────────────────────────────
#
# ResNet-18 feature map sizes for 256×256 input:
#   stem  (after relu+maxpool) : (B, 64,  64,  64)
#   layer1                     : (B, 64,  64,  64)   ← same spatial as stem
#   layer2                     : (B, 128, 32,  32)
#   layer3                     : (B, 256, 16,  16)
#   layer4                     : (B, 512,  8,   8)
#
# Our decoder expects skips at channels [c1, c2, c3, c4, c5] = [32, 64, 128, 256, 512].
# We add a 1×1 adapter to bring ResNet's first output (64ch) → c1 (32ch).

class ResNetEncoder(nn.Module):
    """
    ResNet-18 backbone adapted for 1-channel MRI input.
    Produces 5 skip tensors matching decoder expectations.

    FiLM is applied AFTER each ResNet stage via lightweight adapter layers,
    so pretrained weights are not touched — only the new FiLM projections train.
    """

    CHANNEL_MAP = [64, 64, 128, 256, 512]   # ResNet-18 output channels per level

    def __init__(
        self,
        token_dim: int,
        base_channels: int = 32,
        pretrained: Literal["imagenet", "medicalnet"] = "imagenet",
    ):
        super().__init__()
        import torchvision.models as tvm

        # ── Load backbone ──────────────────────────────────────────────────
        if pretrained == "imagenet":
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            print("[ResNetEncoder] Loaded ImageNet weights")
        else:
            backbone = tvm.resnet18(weights=None)

        # Adapt first conv: 3ch → 1ch (average RGB filters)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained == "imagenet":
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv

        if pretrained == "medicalnet":
            ckpt = "checkpoints/medicalnet_resnet18.pth"
            try:
                raw   = torch.load(ckpt, map_location="cpu")
                sd_3d = raw["state_dict"] if "state_dict" in raw else raw
                # Remove DataParallel "module." prefix
                sd_3d = {k.replace("module.", ""): v for k, v in sd_3d.items()}

                sd_2d = backbone.state_dict()
                loaded, adapted, skipped = [], [], []

                for key, param_2d in sd_2d.items():
                    if key not in sd_3d:
                        skipped.append(key)
                        continue
                    param_3d = sd_3d[key]
                    if param_3d.shape == param_2d.shape:
                        # BN params, bias — copy directly
                        sd_2d[key] = param_3d
                        loaded.append(key)
                    elif param_3d.dim() == 5 and param_2d.dim() == 4:
                        # 3D conv [Co, Ci, D, H, W] → 2D [Co, Ci, H, W]
                        # average over depth dimension
                        w2d = param_3d.mean(dim=2)
                        if w2d.shape == param_2d.shape:
                            sd_2d[key] = w2d
                            adapted.append(key)
                        else:
                            skipped.append(key)
                    else:
                        skipped.append(key)

                backbone.load_state_dict(sd_2d)
                print(f"[ResNetEncoder] MedicalNet loaded: "
                      f"{len(loaded)} direct, {len(adapted)} adapted 3D→2D, "
                      f"{len(skipped)} skipped")
            except FileNotFoundError:
                print(f"[ResNetEncoder] WARNING: {ckpt} not found — using random init.")
            except Exception as e:
                print(f"[ResNetEncoder] WARNING: Error loading MedicalNet ({type(e).__name__}: {e}) — using random init.")

        # ── Expose layers ──────────────────────────────────────────────────
        self.stem   = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # stride 2
        self.pool   = backbone.maxpool                                              # stride 2
        self.layer1 = backbone.layer1   # 64ch,  no stride change
        self.layer2 = backbone.layer2   # 128ch, stride 2
        self.layer3 = backbone.layer3   # 256ch, stride 2
        self.layer4 = backbone.layer4   # 512ch, stride 2

        # ── Channel adapters: ResNet ch → decoder expected ch ──────────────
        c1, c2, c3, c4, c5 = base_channels, base_channels*2, base_channels*4, base_channels*8, base_channels*16
        self.adapt = nn.ModuleList([
            nn.Conv2d(64,  c1, 1),   # level 0: 64  → 32
            nn.Conv2d(64,  c2, 1),   # level 1: 64  → 64
            nn.Conv2d(128, c3, 1),   # level 2: 128 → 128  (identity if base=32)
            nn.Conv2d(256, c4, 1),   # level 3: 256 → 256
            nn.Conv2d(512, c5, 1),   # level 4: 512 → 512
        ])
        self.norms = nn.ModuleList([nn.GroupNorm(8, ch) for ch in [c1, c2, c3, c4, c5]])

        # ── Lightweight FiLM after each level (new weights, trains from scratch) ──
        self.films = nn.ModuleList([FiLM(token_dim, ch) for ch in [c1, c2, c3, c4, c5]])

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, token: torch.Tensor) -> List[torch.Tensor]:
        """Returns [s0, s1, s2, s3, s4] — 5 skip tensors for U-Net decoder."""
        s = self.stem(x)         # (B, 64, H/2,  W/2)
        # NOTE: maxpool is intentionally skipped to preserve 256x256 output resolution
        # layer1 receives H/2 features directly (no extra stride)
        r0 = s                   # skip at stem resolution  H/2
        r1 = self.layer1(s)      # (B, 64,  H/2,  W/2)
        r2 = self.layer2(r1)     # (B, 128, H/4,  W/4)
        r3 = self.layer3(r2)     # (B, 256, H/8,  W/8)
        r4 = self.layer4(r3)     # (B, 512, H/16, W/16)

        skips = []
        for feat, adapt, norm, film in zip([r0, r1, r2, r3, r4],
                                            self.adapt, self.norms, self.films):
            skips.append(self.act(film(norm(adapt(feat)), token)))
        return skips   # [s0..s4], channels = [c1, c2, c3, c4, c5]


# ─────────────────────────────────────────────
# 5. Decoder blocks (shared by both encoder variants)
# ─────────────────────────────────────────────

class AttentionGate(nn.Module):
    def __init__(self, in_ch_x, in_ch_g, inter_ch):
        super().__init__()
        self.theta_x = nn.Conv2d(in_ch_x, inter_ch, 1)
        self.phi_g   = nn.Conv2d(in_ch_g, inter_ch, 1)
        self.psi     = nn.Conv2d(inter_ch, 1, 1)
        self.act     = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, g):
        theta_x = self.theta_x(x)
        phi_g   = self.phi_g(g)
        if phi_g.shape[-2:] != theta_x.shape[-2:]:
            phi_g = F.interpolate(phi_g, size=theta_x.shape[-2:], mode="bilinear", align_corners=False)
        attn = self.sigmoid(self.psi(self.act(theta_x + phi_g)))  # (B,1,H,W)
        return x * attn


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, token_dim):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.attn = AttentionGate(skip_ch, in_ch // 2, skip_ch // 2)
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch, token_dim)

    def forward(self, x, skip, token):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.attn(skip, x)
        return self.conv(torch.cat([x, skip], dim=1), token)


# ─────────────────────────────────────────────
# 6. Full model
# ─────────────────────────────────────────────

class FieldConditionedAttentionUNet(nn.Module):
    """
    Attention U-Net with FiLM-based Field Token conditioning.

    Args:
        pretrained_encoder: "none" | "imagenet" | "medicalnet"
            "none"       — scratch ConvBlock encoder (ablation baseline, fast)
            "imagenet"   — ResNet-18 ImageNet encoder (frozen by default, FiLM fine-tuned)
            "medicalnet" — ResNet-18 MedicalNet encoder (requires local checkpoint)

        freeze_encoder: if True, freezes backbone weights (only FiLM + decoder train).
            Set False to allow full fine-tuning (use smaller lr for backbone, see train.py).

    Forward:
        output_dict = model(x, field_in, field_out)
        output_dict["output"]   : (B, 1, H, W)  synthesized slice in [-1, 1]
        output_dict["features"] : list of 9 intermediate tensors for perceptual / anatomy loss
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        field_embed_dim: int = 32,
        pretrained_encoder: Literal["none", "imagenet", "medicalnet"] = "none",
        freeze_encoder: bool = True,
    ):
        super().__init__()

        self.pretrained_encoder = pretrained_encoder
        self.field_token = FieldToken(field_embed_dim)
        token_dim = self.field_token.token_dim   # 2 * field_embed_dim

        c1, c2, c3, c4, c5 = (base_channels * (2**i) for i in range(5))

        # ── Encoder ────────────────────────────────────────────────────────
        if pretrained_encoder == "none":
            self.enc_type = "scratch"
            self.inc   = ConvBlock(in_channels, c1, token_dim)
            self.down1 = Down(c1, c2, token_dim)
            self.down2 = Down(c2, c3, token_dim)
            self.down3 = Down(c3, c4, token_dim)
            self.down4 = Down(c4, c5, token_dim)
        else:
            self.enc_type = "resnet"
            self.backbone = ResNetEncoder(
                token_dim=token_dim,
                base_channels=base_channels,
                pretrained=pretrained_encoder,
            )
            if freeze_encoder:
                # Freeze backbone weights, leave FiLM + adapters trainable
                for name, param in self.backbone.named_parameters():
                    if not any(k in name for k in ("film", "adapt", "norms")):
                        param.requires_grad_(False)
                print(f"[encoder] Backbone frozen — only FiLM layers + adapters train. "
                      "Set freeze_encoder=False to fine-tune all weights.")

        # ── Decoder ────────────────────────────────────────────────────────
        self.up1 = Up(c5, c4, c4, token_dim)
        self.up2 = Up(c4, c3, c3, token_dim)
        self.up3 = Up(c3, c2, c2, token_dim)
        self.up4 = Up(c2, c1, c1, token_dim)
        # ResNet encoder: stem stride=2 (no maxpool) → output is H/2
        # Need one extra upsample to restore full H×W resolution
        # Not used for scratch encoder (already at full resolution)
        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2),
            nn.GroupNorm(8, c1),
            nn.ReLU(inplace=True),
        )

        # ── Output head ────────────────────────────────────────────────────
        self.outc    = nn.Conv2d(c1, in_channels, 1)
        self.out_act = nn.Tanh()

    def _encode_scratch(self, x, token):
        x1 = self.inc(x, token)
        x2 = self.down1(x1, token)
        x3 = self.down2(x2, token)
        x4 = self.down3(x3, token)
        x5 = self.down4(x4, token)
        return [x1, x2, x3, x4, x5]

    def forward(self, x: torch.Tensor, field_in: torch.Tensor, field_out: torch.Tensor) -> dict:
        token = self.field_token(field_in, field_out)   # (B, token_dim)

        if self.enc_type == "scratch":
            skips = self._encode_scratch(x, token)
        else:
            skips = self.backbone(x, token)

        x1, x2, x3, x4, x5 = skips

        d1 = self.up1(x5, x4, token)
        d2 = self.up2(d1, x3, token)
        d3 = self.up3(d2, x2, token)
        d4 = self.up4(d3, x1, token)
        # ResNet encoder outputs at H/2 — one more upsample needed
        if self.enc_type == "resnet":
            d4 = self.up5(d4)

        out = self.out_act(self.outc(d4))

        return {
            "output":   out,
            "features": [x1, x2, x3, x4, x5, d1, d2, d3, d4],
        }

    def unfreeze_encoder(self, lr_scale: float = 0.1):
        """
        Call after initial training with frozen encoder to enable full fine-tuning.
        Returns parameter groups for optimizer: backbone at lr_scale * base_lr.

        Usage in train.py:
            groups = model.unfreeze_encoder(lr_scale=0.1)
            optimizer = torch.optim.Adam(groups, lr=cfg.lr)
        """
        if self.enc_type != "resnet":
            return None
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        print("[encoder] Unfrozen. Use separate LR group for backbone (lr_scale={lr_scale}).")
        return lr_scale

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())