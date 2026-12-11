from __future__ import annotations
import math
import re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

def tokenize(caption: str) -> list[str]: return re.findall(r"[\w']+|[^\w\s]", caption.lower(), flags=re.UNICODE)

class ImageCaptionDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(self,directory: str | Path,image_size: int,vocabulary: dict[str, int] | None = None,max_caption_length: int = 64) -> None:
        self.directory = Path(directory).expanduser()
        if not self.directory.is_dir(): raise FileNotFoundError(f"Dataset dir not exist: {self.directory}")
        if image_size < 8: raise ValueError("image_size >= 8")
        if max_caption_length < 1: raise ValueError("max_caption_length > 0")
        self.image_size = image_size
        self.max_caption_length = max_caption_length
        self.image_paths = sorted(self.directory.glob("*.png"))
        if not self.image_paths: raise ValueError(f"No png images found in {self.directory}")
        self.captions: list[str] = []
        for img_path in self.image_paths:
            cap_path = img_path.with_suffix(".txt")
            if not cap_path.is_file(): raise FileNotFoundError(f"Missing caption file for {img_path.name}: {cap_path.name}")
            caption = cap_path.read_text(encoding="utf-8").strip()
            if not caption: raise ValueError(f"Caption: {cap_path} is empty")
            self.captions.append(caption)
        if vocabulary is None:
            words = sorted({word for caption in self.captions for word in tokenize(caption)})
            self.vocabulary = {"<pad>": 0, "<unk>": 1}
            self.vocabulary.update({word: index + 2 for index, word in enumerate(words)})
        else: self.vocabulary = vocabulary

    def __len__(self) -> int: return len(self.image_paths)
    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        with Image.open(self.image_paths[index]) as source:
            img = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            pixels = torch.from_numpy(np.array(img).copy())
        pixels = pixels.permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        word_ids = [self.vocabulary.get(word, self.vocabulary["<unk>"]) for word in tokenize(self.captions[index])[: self.max_caption_length]]
        if not word_ids: word_ids = [self.vocabulary["<unk>"]]
        token_ids = torch.zeros(self.max_caption_length, dtype=torch.long)
        token_ids[:len(word_ids)] = torch.tensor(word_ids, dtype=torch.long)
        token_mask = token_ids.ne(self.vocabulary["<pad>"])
        return pixels, token_ids, token_mask

def batch_cnt(channels: int) -> int:
    for x in (8, 4, 2): 
        if channels % x == 0: return x 
    return 1

# Generate time step based embeddings for denoising step
class TimeEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        self.projection = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.SiLU(),
            nn.Linear(width * 4, width * 4)
        )

    def forward(self, timesteps: Tensor) -> Tensor:
        scale = math.log(10000) / max((self.width // 2) - 1, 1)
        angles = timesteps.float().unsqueeze(1) *  torch.exp(torch.arange( self.width // 2, device=timesteps.device, dtype=torch.float32) * -scale).unsqueeze(0)
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1) # timestep based embedding generaterd using sin and cos
        if embedding.shape[1] < self.width: embedding = F.pad(embedding, (0, self.width - embedding.shape[1])) # incase width was odd leading to floor from width // 2 
        return self.projection(embedding)

class UnetComponent(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_width: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(batch_cnt(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.condition = nn.Linear(condition_width, out_channels * 2)
        self.norm2 = nn.GroupNorm(batch_cnt(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, inputs: Tensor, condition: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        scale, shift = self.condition(F.silu(condition)).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv2(F.silu(hidden))
        return (hidden + self.skip(inputs)) / math.sqrt(2.0)

class CaptionUNet(nn.Module):
    def __init__(self, vocabulary_size: int, base_channels: int, text_width: int) -> None:
        super().__init__()
        condition_width = base_channels * 4
        self.text_embedding = nn.Embedding(vocabulary_size, text_width, padding_idx=0)
        self.text_projection = nn.Sequential(
            nn.Linear(text_width, condition_width),
            nn.SiLU(),
            nn.Linear(condition_width, condition_width)
        )
        self.time_embedding = TimeEmbedding(base_channels)
        self.input = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)
        self.down1 = UnetComponent(base_channels, base_channels, condition_width)
        self.reduce1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.down2 = UnetComponent(base_channels * 2, base_channels * 2, condition_width)
        self.reduce2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)
        self.middle = UnetComponent(base_channels * 4, base_channels * 4, condition_width)
        self.up2 = UnetComponent(base_channels * 6, base_channels * 2, condition_width)
        self.up1 = UnetComponent(base_channels * 3, base_channels, condition_width)
        self.output_norm = nn.GroupNorm(batch_cnt(base_channels), base_channels)
        self.output = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

    def forward(self, noisy_images: Tensor, timesteps: Tensor, token_ids: Tensor, token_mask: Tensor) -> Tensor:
        text = self.text_embedding(token_ids)
        weights = token_mask.unsqueeze(-1).to(text.dtype)
        text = (text * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        condition = self.time_embedding(timesteps) + self.text_projection(text)

        # Downsample Unet
        # (batch,3,64,64) -> (batch,64,64,64)  
        first = self.down1(self.input(noisy_images), condition)
        # .. -> (batch,128,32,32)  
        second = self.down2(self.reduce1(first), condition)
        # .. -> (batch,256,16,16)
        middle = self.middle(self.reduce2(second), condition)

        # Upsample Unet
        hidden = F.interpolate(middle, size=second.shape[-2:], mode="nearest")
        # Residuals added at every upsample
        hidden = self.up2(torch.cat((hidden, second), dim=1), condition)
        hidden = F.interpolate(hidden, size=first.shape[-2:], mode="nearest")
        hidden = self.up1(torch.cat((hidden, first), dim=1), condition)
        return self.output(F.silu(self.output_norm(hidden)))


