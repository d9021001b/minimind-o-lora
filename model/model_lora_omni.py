import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can only wrap nn.Linear")
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for param in self.base_layer.parameters():
            param.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False, device=device, dtype=dtype)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scale


def _resolve_parent(root, dotted_name):
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_lora_omni(model, rank=8, alpha=16, dropout=0.0, target="ocr"):
    wrapped = []
    target_markers = {
        "ocr": ("model.layers.", "vision_proj."),
        "ocr_wide": ("model.layers.", "vision_proj.", "lm_head"),
        "asr": ("model.layers.", "audio_proj.", "lm_head"),
        "audio": ("audio_proj.",),
        "thinker": ("model.layers.",),
        "vision": ("vision_proj.",),
        "all_square": ("",),
    }[target]

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if isinstance(module, LoRALinear):
            continue
        if name.startswith(("vision_encoder.", "audio_encoder.")):
            continue
        if not any(marker in name for marker in target_markers):
            continue
        if target not in ("ocr_wide", "asr") and module.in_features != module.out_features:
            continue
        parent, child_name = _resolve_parent(model, name)
        setattr(parent, child_name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
        wrapped.append(name)
    return wrapped


def lora_state_dict(model):
    return {k: v.detach().cpu().half() for k, v in model.state_dict().items() if ".lora_" in k}


def save_lora_omni(model, path):
    torch.save(lora_state_dict(model), path)


def load_lora_omni(model, path, strict=False):
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(f"LoRA load mismatch: missing={missing}, unexpected={unexpected}")
    return missing, unexpected
