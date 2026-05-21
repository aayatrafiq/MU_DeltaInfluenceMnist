import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import copy

# Config
BATCH_SIZE = 64
EPOCHS = 3
FISHER_SAMPLES = 1500
ALPHA = 2e-3
DAMPING = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data Setup
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
full_train = datasets.MNIST('./data', train=True, download=True, transform=transform)
full_test = datasets.MNIST('./data', train=False, download=True, transform=transform)

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 10)
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

def get_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(dim=1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total

def apply_delta_influence(base_model, forget_class):
    model = copy.deepcopy(base_model)
    
    # Identify indices
    train_targets = full_train.targets.numpy()
    retain_idx = np.where(train_targets != forget_class)[0]
    forget_idx = np.where(train_targets == forget_class)[0]
    
    retain_loader = DataLoader(Subset(full_train, retain_idx), batch_size=BATCH_SIZE, shuffle=True)
    forget_loader = DataLoader(Subset(full_train, forget_idx), batch_size=BATCH_SIZE, shuffle=True)

    # 1. Compute Fisher
    fisher_diag = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    count = 0
    for x, y in retain_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        for i in range(x.size(0)):
            if count >= FISHER_SAMPLES: break
            model.zero_grad()
            F.cross_entropy(model(x[i:i+1]), y[i:i+1]).backward()
            for n, p in model.named_parameters():
                fisher_diag[n] += p.grad.data ** 2
            count += 1
        if count >= FISHER_SAMPLES: break
    for n in fisher_diag: fisher_diag[n] /= count

    # 2. Compute Forget Gradient
    forget_grad = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    num_batches = 0
    for x, y in forget_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        model.zero_grad()
        F.cross_entropy(model(x), y).backward()
        for n, p in model.named_parameters():
            forget_grad[n] += p.grad.data
        num_batches += 1
    for n in forget_grad: forget_grad[n] /= num_batches

    # 3. Apply Newton Step
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.add_(ALPHA * (1.0 / (fisher_diag[n] + DAMPING)) * forget_grad[n])
    return model

# Main Execution Loop
print("Training base model...")
base_model = SimpleMLP().to(DEVICE)
optimizer = optim.Adam(base_model.parameters(), lr=0.001)
for _ in range(EPOCHS):
    for x, y in DataLoader(full_train, batch_size=BATCH_SIZE, shuffle=True):
        optimizer.zero_grad()
        F.cross_entropy(base_model(x.to(DEVICE)), y.to(DEVICE)).backward()
        optimizer.step()

results = []
print(f"{'Class':<10} | {'Base Retain':<12} | {'Base Forget':<12} | {'Post Retain':<12} | {'Post Forget':<12}")
print("-" * 70)

for c in range(10):
    # Setup test loaders for this specific class
    test_targets = full_test.targets.numpy()
    retain_test_idx = np.where(test_targets != c)[0]
    forget_test_idx = np.where(test_targets == c)[0]
    
    retain_test_loader = DataLoader(Subset(full_test, retain_test_idx), batch_size=BATCH_SIZE)
    forget_test_loader = DataLoader(Subset(full_test, forget_test_idx), batch_size=BATCH_SIZE)
    full_test_loader = DataLoader(full_test, batch_size=BATCH_SIZE)

    # Perform Unlearning
    unlearned_model = apply_delta_influence(base_model, c)
    
    # Calculate Metrics
    b_ret = get_accuracy(base_model, retain_test_loader)
    b_for = get_accuracy(base_model, forget_test_loader)
    u_ret = get_accuracy(unlearned_model, retain_test_loader)
    u_for = get_accuracy(unlearned_model, forget_test_loader)
    
    print(f"{c:<10} | {b_ret:<12.2f} | {b_for:<12.2f} | {u_ret:<12.2f} | {u_for:<12.2f}")