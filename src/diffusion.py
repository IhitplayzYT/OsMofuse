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


class DiffusionModel:

    def __init__(self,data_dir: str | Path,*,image_size: int = 64,batch: int = 8,lr: float = 1e-4,timesteps: int = 1000,device: str | torch.device | None = None,base_channels: int = 64,max_caption_length: int = 64,n_workers: int = 0,seed: int | None = None) -> None:
        if batch < 1 or timesteps < 2 or base_channels < 8: raise ValueError("batch > 0, timesteps >= 2, and base_channels >= 8")
        if lr <= 0: raise ValueError("lr > 0")
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        self.dataset = ImageCaptionDataset(data_dir, image_size, max_caption_length=max_caption_length)
        self.vocab = self.dataset.vocabulary
        self.image_size = image_size
        self.batch = batch
        self.timesteps = timesteps
        self.max_caption_length = max_caption_length
        self.n_workers = n_workers
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CaptionUNet(len(self.vocab), base_channels, base_channels * 2).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.betas = torch.linspace(1e-4, 0.02, timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.lr = lr
        self.base_channels = base_channels

    def train(self, epochs: int) -> list[float]:
        if epochs < 1: raise ValueError("epochs >= 1")
        loader = DataLoader(self.dataset,batch_size=self.batch,shuffle=True,num_workers=self.n_workers,pin_memory=self.device.type == "cuda")
        self.model.train()
        epoch_loss: list[float] = []
        for _ in range(epochs):
            weighted_loss,n = 0.0,0
            for imgs, token_ids, token_mask in loader:
                img = imgs.to(self.device, non_blocking=True)
                tok_ids = token_ids.to(self.device, non_blocking=True)
                tok_mask = token_mask.to(self.device, non_blocking=True)
                batch = img.shape[0]
                steps = torch.randint(0, self.timesteps, (batch,), device=self.device)
                noise = torch.randn_like(img)
                alpha_bar = self.alpha_bars[steps, None, None, None] # unsqueeze 3 times for broadcasting
                # Noising eqn
                # x_t = x * sqrt(a_bar[t]) + sqrt(1 - a_bar[t]) * noise
                img_t = alpha_bar.sqrt() * img + (1 - alpha_bar).sqrt() * noise
                pred = self.model(img_t, steps, tok_ids, tok_mask)
                loss = F.mse_loss(pred, noise) # Reverse process loss is proved to be MSE
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                self.optim.step()
                weighted_loss += loss.detach().item() * batch
                n += batch
            epoch_loss.append(weighted_loss / n) # loss = sum(bi * li)/ sum(bi)
        return epoch_loss

    @torch.no_grad()
    def sample(self, captions) -> Tensor:
        if not captions: raise ValueError("Atleast 1 caption required")
        if isinstance(captions, str): captions = [captions]
        token_ids = torch.zeros((len(captions), self.max_caption_length), dtype=torch.long, device=self.device)
        for row, caption in enumerate(captions):
            tokens = [self.vocab.get(word, self.vocab["<unk>"]) for word in tokenize(caption)[: self.max_caption_length]] or [self.vocab["<unk>"]]
            token_ids[row, : len(tokens)] = torch.tensor(tokens, device=self.device)
        token_mask = token_ids.ne(self.vocab["<pad>"])

        training = self.model.training
        self.model.eval()

        imgs = torch.randn(len(captions), 3, self.image_size, self.image_size, device=self.device)
        for step in reversed(range(self.timesteps)):
            steps = torch.full((len(captions),), step, device=self.device, dtype=torch.long)
            pred_noise = self.model(imgs, steps, token_ids, token_mask)
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]
            # mean = (x_t - (beta_t/sqrt(1-alpha_bar_t)) * noise)/sqrt(alpha_t)
            mean = (imgs - (beta / (1 - alpha_bar).sqrt()) * pred_noise) / alpha.sqrt()
            if step > 0:
                prev_alpha_bar = self.alpha_bars[step - 1]
                # var = beta_t * ((1 - alpha_bar_t-1) / (1 - alpha_bar_t))
                var = beta * ((1 - prev_alpha_bar) / (1 - alpha_bar))
                # x_t-1 = mean + sd * noise 
                # We add this additional noise to denosied img so that denoised image isnt a direct copy of training i.e to make it stochastic denoising
                imgs = mean + var.sqrt() * torch.randn_like(imgs)
            else:
                imgs = mean
        if training: self.model.train()
        return imgs.clamp(-1, 1)

    def save(self, path) -> None: torch.save({"model": self.model.state_dict(),"optimizer": self.optim.state_dict(),"vocabulary": self.vocab,"config": {"image_size": self.image_size,"batch": self.batch,"lr": self.lr,"timesteps": self.timesteps,"base_channels": self.base_channels,"max_caption_length": self.max_caption_length}}, Path(path))
    
    def load(self, path, *, load_optimizer: bool = True) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        if ckpt["vocabulary"] != self.vocab: raise ValueError("Checkpoint vocab not match the dataset vocab")
        self.model.load_state_dict(ckpt["model"])
        if load_optimizer: self.optimizer.load_state_dict(ckpt["optimizer"])