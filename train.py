import torch
import torch.nn as nn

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