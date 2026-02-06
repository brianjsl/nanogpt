import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class ShakespeareDataset(Dataset):
    def __init__(self, split = "train", block_size: int = 64, device: torch.device = torch.device("cpu")):
        with open('data/shakespeare/input.txt', 'r', encoding='utf-8') as f:
            text = f.read()
        chars = sorted(list(set(text)))
        vocab_size = len(chars)
        self.vocab_size = vocab_size
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.block_size = block_size
        self.split = split
        data = torch.tensor(self.encode(text), dtype = torch.long)
        n = int(len(data) * 0.9)
        if self.split == "train":
            self.data = data[:n]
        elif self.split == "validation":
            self.data = data[n:]
        else:
            raise ValueError("unknown split.")
        self.device = device

    def encode(self, s: torch.Tensor):
        return [self.stoi[c] for c in s]
    
    def decode(self, l: List[int] | torch.Tensor):
        return [self.itos[i] for i in l]
    
    def __len__(self):
        return 99999999
    
    def __getitem__(self, idx):
        idx = torch.randint(0, len(self.data) - self.block_size, size = [1])
        xb = self.data[idx: idx + self.block_size].to(self.device)
        yb = self.data[idx+1:idx + self.block_size + 1].to(self.device)
        return xb, yb
