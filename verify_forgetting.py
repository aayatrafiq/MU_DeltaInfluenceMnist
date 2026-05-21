import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import copy

# ==========================================
# Config — must match your unlearning script
# ==========================================
BATCH_SIZE   = 64
FORGET_CLASS = 8
EPOCHS       = 3
FISHER_SAMPLES = 1500
ALPHA        = 2e-3
DAMPING      = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# Data
# ==========================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

full_train = datasets.MNIST('./data', train=True,  download=True, transform=transform)
full_test  = datasets.MNIST('./data', train=False, download=True, transform=transform)

train_targets = full_train.targets.numpy()
test_targets  = full_test.targets.numpy()

retain_train_idx = np.where(train_targets != FORGET_CLASS)[0]
forget_train_idx = np.where(train_targets == FORGET_CLASS)[0]
retain_test_idx  = np.where(test_targets  != FORGET_CLASS)[0]
forget_test_idx  = np.where(test_targets  == FORGET_CLASS)[0]

full_train_loader   = DataLoader(full_train,                            batch_size=BATCH_SIZE, shuffle=True)
retain_train_loader = DataLoader(Subset(full_train, retain_train_idx),  batch_size=BATCH_SIZE, shuffle=True)
forget_train_loader = DataLoader(Subset(full_train, forget_train_idx),  batch_size=BATCH_SIZE, shuffle=True)
retain_test_loader  = DataLoader(Subset(full_test,  retain_test_idx),   batch_size=BATCH_SIZE, shuffle=False)
forget_test_loader  = DataLoader(Subset(full_test,  forget_test_idx),   batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# Model definition
# ==========================================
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

def train_model(model, loader, epochs=EPOCHS):
    opt = optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return model

def apply_delta_influence(model):
    model = copy.deepcopy(model)
    model.eval()

    # Fisher diagonal over retain set
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    count = 0
    for x, y in retain_train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        for i in range(x.size(0)):
            if count >= FISHER_SAMPLES: break
            model.zero_grad()
            F.cross_entropy(model(x[i:i+1]), y[i:i+1]).backward()
            for n, p in model.named_parameters():
                fisher[n] += p.grad.data ** 2
            count += 1
        if count >= FISHER_SAMPLES: break
    for n in fisher:
        fisher[n] /= count

    # Forget-set gradient
    fg = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    nb = 0
    for x, y in forget_train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        model.zero_grad()
        F.cross_entropy(model(x), y).backward()
        for n, p in model.named_parameters():
            fg[n] += p.grad.data
        nb += 1
    for n in fg:
        fg[n] /= nb

    # Newton step
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.add_(ALPHA * (1.0 / (fisher[n] + DAMPING)) * fg[n])

    return model

# ==========================================
# Build the three models we'll compare
# ==========================================
print("Training base model (full dataset)...")
base_model = train_model(SimpleMLP().to(DEVICE), full_train_loader)

print("Applying Delta-Influence unlearning...")
unlearned_model = apply_delta_influence(base_model)

print("Training retrain model (retain set only — ground truth)...")
retrain_model = train_model(SimpleMLP().to(DEVICE), retain_train_loader)

print("All three models ready.\n")

# ==========================================
# Check 1: Accuracy
# ==========================================
def accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += model(x).argmax(1).eq(y).sum().item()
            total   += y.size(0)
    return 100.0 * correct / total

print("=" * 55)
print("CHECK 1: Accuracy")
print("=" * 55)
print(f"{'Model':<20} {'Retain Acc':>12} {'Forget Acc':>12}")
print("-" * 55)
for name, m in [("Base", base_model), ("Unlearned", unlearned_model), ("Retrain", retrain_model)]:
    ra = accuracy(m, retain_test_loader)
    fa = accuracy(m, forget_test_loader)
    print(f"{name:<20} {ra:>11.2f}% {fa:>11.2f}%")
print()

# ==========================================
# Check 2: Confidence & Entropy on digit 8
# ==========================================
# A truly forgetful model should be uncertain — spreading probability
# mass across classes rather than concentrating on class 8.
print("=" * 55)
print("CHECK 2: Confidence & Entropy on Forget Class")
print("=" * 55)

def confidence_and_entropy(model, loader):
    model.eval()
    conf_on_class, entropies = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            probs = F.softmax(model(x), dim=1).cpu()
            conf_on_class.extend(probs[:, FORGET_CLASS].tolist())
            ent = -(probs * (probs + 1e-9).log()).sum(dim=1)
            entropies.extend(ent.tolist())
    return np.mean(conf_on_class), np.mean(entropies)

max_entropy = np.log(10)  # log(num_classes) — perfectly uncertain
for name, m in [("Base", base_model), ("Unlearned", unlearned_model), ("Retrain", retrain_model)]:
    conf, ent = confidence_and_entropy(m, forget_test_loader)
    print(f"{name:<20}  Confidence on class {FORGET_CLASS}: {conf:.4f}  |  Entropy: {ent:.4f} (max={max_entropy:.4f})")
print()

# ==========================================
# Check 3: Loss comparison (closest to retrain = best unlearning)
# ==========================================
print("=" * 55)
print("CHECK 3: Average Loss on Forget Set")
print("=" * 55)

def avg_loss(model, loader):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            total += F.cross_entropy(model(x), y, reduction='sum').item()
            n     += y.size(0)
    return total / n

base_loss     = avg_loss(base_model,     forget_test_loader)
unlearn_loss  = avg_loss(unlearned_model, forget_test_loader)
retrain_loss  = avg_loss(retrain_model,   forget_test_loader)

print(f"  Base model     loss on forget set: {base_loss:.4f}")
print(f"  Unlearned      loss on forget set: {unlearn_loss:.4f}")
print(f"  Retrain model  loss on forget set: {retrain_loss:.4f}  ← ground truth")
print(f"\n  Gap (unlearned vs retrain): {abs(unlearn_loss - retrain_loss):.4f}  (closer = better)")
print()

# ==========================================
# Check 4: Membership Inference Attack (MIA)
# ==========================================
# A model that still remembers forget samples will have LOWER loss on them
# (it's seen them in training) vs. unseen test samples of the same class.
# If unlearning worked, forget-train and forget-test losses should look the same.
# We train a simple binary classifier: loss -> member (1) or non-member (0).
print("=" * 55)
print("CHECK 4: Membership Inference Attack")
print("=" * 55)

def get_per_sample_loss(model, loader):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            for i in range(x.size(0)):
                l = F.cross_entropy(model(x[i:i+1]), y[i:i+1]).item()
                losses.append(l)
    return np.array(losses)

def run_mia(model, name):
    # Members   = forget TRAIN set (model saw these during training)
    # Non-members = forget TEST  set (model never saw these)
    member_losses     = get_per_sample_loss(model, forget_train_loader)
    non_member_losses = get_per_sample_loss(model, forget_test_loader)

    # Features: loss value. Label: 1=member, 0=non-member
    X = np.concatenate([member_losses, non_member_losses]).reshape(-1, 1)
    y = np.array([1] * len(member_losses) + [0] * len(non_member_losses))

    # Shuffle and split
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Simple threshold classifier: lower loss → more likely a member
    # Sweep thresholds and pick the best accuracy
    best_acc = 0.5
    for thresh in np.percentile(X_train, np.arange(0, 100, 2)):
        preds = (X_test < thresh).astype(int).flatten()
        acc   = (preds == y_test).mean()
        if acc > best_acc:
            best_acc = acc

    # Also report mean losses for interpretability
    print(f"  [{name}]")
    print(f"    Member loss (train forget):     {member_losses.mean():.4f}")
    print(f"    Non-member loss (test forget):  {non_member_losses.mean():.4f}")
    print(f"    MIA accuracy:  {best_acc*100:.1f}%  ← 50% = random = perfect forgetting")
    print()

run_mia(base_model,     "Base Model")
run_mia(unlearned_model,"Unlearned Model")
run_mia(retrain_model,  "Retrain Model (ground truth)")

# ==========================================
# Plot: all checks as a visual summary
# ==========================================
models       = ['Base', 'Unlearned', 'Retrain']
forget_accs  = [accuracy(m, forget_test_loader)   for m in [base_model, unlearned_model, retrain_model]]
forget_losses= [avg_loss(m, forget_test_loader)    for m in [base_model, unlearned_model, retrain_model]]
confs        = [confidence_and_entropy(m, forget_test_loader)[0] for m in [base_model, unlearned_model, retrain_model]]
entropies    = [confidence_and_entropy(m, forget_test_loader)[1] for m in [base_model, unlearned_model, retrain_model]]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
colors = ['#2196F3', '#FF9800', '#4CAF50']

metrics = [
    (forget_accs,   "Forget Accuracy (%)",         "Lower = more forgotten",    True),
    (forget_losses, "Loss on Forget Set",           "Higher = more forgotten",   False),
    (confs,         f"Confidence on Class {FORGET_CLASS}", "Lower = more forgotten", True),
    (entropies,     "Prediction Entropy",           "Higher = more uncertain",   False),
]

for ax, (vals, title, subtitle, lower_better) in zip(axes, metrics):
    bars = ax.bar(models, vals, color=colors, edgecolor='white', linewidth=1.2)
    ax.set_title(f"{title}\n({subtitle})", fontsize=9, pad=8)
    ax.set_ylim(0, max(vals) * 1.35)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)

fig.suptitle(f'Forgetting Verification — Digit {FORGET_CLASS} (Unlearned vs Retrain is the key comparison)',
             fontsize=11, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('forgetting_verification.png', dpi=150, bbox_inches='tight')
print("Plot saved: forgetting_verification.png")
