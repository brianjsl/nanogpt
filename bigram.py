import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional
from tqdm import tqdm
from data.shakespeare.dataset import ShakespeareDataset

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor]):
        logits = self.token_embedding_table(idx) 

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy (logits, targets)
    
        return logits, loss
    
    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        # idx is (B, T)
        for _ in range(max_new_tokens):
            logits = self.token_embedding_table(idx)
            logits = logits[:, -1, :]  #(B, C)
            probs = F.softmax(logits) # (B, C)
            idx_new = torch.multinomial(probs, num_samples = 1) # (B, 1)
            idx = torch.concat([idx, idx_new], dim = 1)

        return idx
        
class NanoGPT(nn.Module):
    def __init__(self):
        super().__init__()

def train(model: nn.Module, dataloader: DataLoader, steps: int, batch_size: int = 32):
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    curr_steps = 0
    for xb, yb in tqdm(dataloader, total = steps):
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none = True) 
        loss.backward()
        optimizer.step()
        tqdm.write(f'loss: {loss.item()}')
        if curr_steps == steps:
            break 

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ShakespeareDataset(device = device)
    loader = DataLoader(dataset, 100, shuffle = True)
    vocab_size = dataset.vocab_size
    train(bigram, loader, 10000, 32)
    idx = torch.zeros((1, 1), dtype = torch.long)
    print(''.join(dataset.decode(bigram.generate(idx = idx, max_new_tokens = 100)[0].tolist())))