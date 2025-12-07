import timm
import torch
import torchvision.transforms as T
from PIL import Image


class ViTPatchExtractor:
    """Extract per-patch embeddings from a pretrained timm ViT model.

    Notes:
    - This uses the model's `patch_embed` to obtain patch tokens, applies positional embeddings and the transformer blocks, and returns per-patch embeddings (no CLS token).
    - Works with common timm ViT implementations (vit_base_patch16_224, etc.).
    """

    def __init__(self, model_name='vit_base_patch16_224', device='cpu', pretrained=True):
        self.device = device
        self.model = timm.create_model(model_name, pretrained=pretrained)
        self.model.eval()
        self.model.to(device)
        # get components
        self.patch_embed = getattr(self.model, 'patch_embed', None)
        self.pos_embed = getattr(self.model, 'pos_embed', None)
        self.blocks = getattr(self.model, 'blocks', None)
        self.norm = getattr(self.model, 'norm', None)
        self.embed_dim = getattr(self.model, 'embed_dim', None) or getattr(self.model, 'embed_dim', None)

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def extract(self, pil_img: Image.Image):
        x = self.transform(pil_img).unsqueeze(0).to(self.device)  # [1,3,224,224]
        # patch_embed typically returns [B, N, C]
        with torch.no_grad():
            tokens = self.patch_embed(x)  # [B, N, C]
            # add pos embedding if available
            if self.pos_embed is not None:
                # pos_embed shape [1, N+1, C] often
                pos = self.pos_embed
                # if pos has cls token, remove it
                if pos.size(1) == tokens.size(1) + 1:
                    pos = pos[:, 1:, :]
                tokens = tokens + pos.to(tokens.device)
            # pass through transformer blocks if available
            if self.blocks is not None:
                # many timm ViT blocks accept [B, N, C] as input
                for blk in self.blocks:
                    tokens = blk(tokens)
            if self.norm is not None:
                tokens = self.norm(tokens)
            # return patches for batch 0 as CPU numpy
            out = tokens[0].cpu()
        return out
