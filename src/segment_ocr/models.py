"""Original task adaptation using torchvision and timm model implementations."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision.models import resnet18
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
import timm

CHARSET = "0123456789.-"
ROOT = Path(__file__).resolve().parents[2]
PRETRAINED = ROOT / "weights" / "pretrained"

class Recognizer(nn.Module):
    def __init__(self, kind, pretrained=False):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            base = resnet18(weights=None)
            if pretrained:
                base.load_state_dict(torch.load(PRETRAINED / "resnet18-f37072fd.pth", weights_only=True))
            # Preserve 24 horizontal positions at 384 pixels; vertical stride stays 32.
            base.layer4[0].conv1.stride = (2, 1)
            base.layer4[0].downsample[0].stride = (2, 1)
            self.backbone = nn.Sequential(*list(base.children())[:-2])
            channels = 512
        elif kind == "vit":
            self.backbone = timm.create_model("deit_tiny_patch16_224", pretrained=False,
                                              img_size=(64, 384), num_classes=0)
            if pretrained:
                state = torch.load(PRETRAINED / "deit_tiny_patch16_224-a1311bcf.pth", weights_only=True)["model"]
                state = {k: v for k, v in state.items() if not k.startswith("head.")}
                pos = state["pos_embed"]
                patch = pos[:, 1:].reshape(1, 14, 14, 192).permute(0, 3, 1, 2)
                patch = F.interpolate(patch, size=(4, 24), mode="bicubic", align_corners=False)
                state["pos_embed"] = torch.cat((pos[:, :1], patch.flatten(2).transpose(1, 2)), dim=1)
                self.backbone.load_state_dict(state, strict=True)
            channels = 192
        else:
            raise ValueError(kind)
        self.project = nn.Linear(channels, 256)
        self.sequence = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(256, len(CHARSET) + 1)

    def forward(self, images, lengths):
        if self.kind == "cnn":
            features = self.backbone(images).mean(dim=2).transpose(1, 2)
        else:
            valid = torch.arange(24, device=images.device)[None, :] < lengths[:, None]
            valid = valid[:, None, :].expand(-1, 4, -1).reshape(images.shape[0], 96)
            valid = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
            features = self.backbone.forward_features(images, attn_mask=valid[:, None, None, :])
            features = features[:, 1:].reshape(images.shape[0], 4, 24, 192).mean(dim=1)
        features = self.project(features)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.sequence(packed)
        output, _ = pad_packed_sequence(output, batch_first=True, total_length=24)
        return self.classifier(output).log_softmax(dim=-1)

def detector(pretrained=False):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    if pretrained:
        source = torch.load(PRETRAINED / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth", weights_only=True)
        target = model.state_dict()
        compatible = {k: v for k, v in source.items() if k in target and target[k].shape == v.shape}
        model.load_state_dict(compatible, strict=False)
    return model

def freeze_bn(model):
    # Stable running statistics for small real-image batches.
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()

def decode(log_probs, lengths):
    outputs = []
    for row, length in zip(log_probs.argmax(-1).cpu().tolist(), lengths.cpu().tolist()):
        previous = 0
        text = []
        for token in row[:length]:
            if token and token != previous:
                text.append(CHARSET[token - 1])
            previous = token
        outputs.append("".join(text))
    return outputs
