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

