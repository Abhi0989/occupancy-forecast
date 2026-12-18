import torch, torch.nn as nn

def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class UNet(nn.Module):
    """Past frames stacked as channels -> future occupancy logits."""
    def __init__(self, past=4, future=3, base=32):
        super().__init__()
        self.e1, self.e2, self.e3 = block(past, base), block(base, base * 2), block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2), block(base * 4, base * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(base * 2, base, 2, 2), block(base * 2, base)
        self.out = nn.Conv2d(base, future, 1)
    def forward(self, x):
        a = self.e1(x); b = self.e2(self.pool(a)); c = self.e3(self.pool(b))
        b = self.d2(torch.cat([self.u2(c), b], 1)); a = self.d1(torch.cat([self.u1(b), a], 1))
        return self.out(a)

class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__(); self.ch = ch; self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)
    def forward(self, x, state):
        h, c = state; i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); return h, c

class ConvLSTMNet(nn.Module):
    """Reads the past frames one by one (ConvLSTM), then rolls the memory forward to predict each future step.
    Frames are processed at half resolution inside the recurrent part to keep CPU training fast."""
    def __init__(self, past=4, future=3, hidden=32):
        super().__init__(); self.future = future; self.hidden = hidden
        self.enc = nn.Sequential(block(1, 16), nn.MaxPool2d(2), block(16, hidden))
        self.cell = ConvLSTMCell(hidden, hidden)
        self.up = nn.Sequential(nn.ConvTranspose2d(hidden, hidden, 2, 2), block(hidden, hidden))
        self.head = nn.Conv2d(hidden, 1, 1)
    def forward(self, x):
        B, T, H, W = x.shape; h = x.new_zeros(B, self.hidden, H // 2, W // 2); c = h.clone()
        for t in range(T): h, c = self.cell(self.enc(x[:, t:t + 1]), (h, c))
        outs, z = [], h
        for _ in range(self.future):                                 # roll forward with zero input
            h, c = self.cell(torch.zeros_like(h), (h, c)); outs.append(self.head(self.up(h)))
        return torch.cat(outs, 1)

def build(name, past, future):
    return {"unet": UNet, "convlstm": ConvLSTMNet}[name](past=past, future=future)
