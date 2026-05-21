import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import copy

# ==========================================
# Config
# ==========================================
BATCH_SIZE = 64
FORGET_CLASS = 8          # Digit to unlearn
EPOCHS = 3
FISHER_SAMPLES = 1500
ALPHA = 2e-3              # Newton step learning rate
DAMPING = 1e-4            # Prevents division by zero in F^-1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
print(f"Forget class (digit to unlearn): {FORGET_CLASS}\n")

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

full_train_loader   = DataLoader(full_train, batch_size=BATCH_SIZE, shuffle=True)
retain_train_loader = DataLoader(Subset(full_train, retain_train_idx), batch_size=BATCH_SIZE, shuffle=True)
forget_train_loader = DataLoader(Subset(full_train, forget_train_idx), batch_size=BATCH_SIZE, shuffle=True)
retain_test_loader  = DataLoader(Subset(full_test,  retain_test_idx),  batch_size=BATCH_SIZE, shuffle=False)
forget_test_loader  = DataLoader(Subset(full_test,  forget_test_idx),  batch_size=BATCH_SIZE, shuffle=False)

print(f"Retain train: {len(retain_train_idx)} samples | Forget train: {len(forget_train_idx)} samples")
print(f"Retain test:  {len(retain_test_idx)} samples  | Forget test:  {len(forget_test_idx)} samples\n")

# ==========================================
# Model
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

def evaluate(model):
    """Returns (retain_acc%, forget_acc%)"""
    model.eval()
    def acc(loader):
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(dim=1)
                correct += pred.eq(y).sum().item()
                total += y.size(0)
        return 100.0 * correct / total
    return acc(retain_test_loader), acc(forget_test_loader)

# ==========================================
# Step 1: Train base model on full dataset
# ==========================================
print("=" * 50)
print("Step 1: Training base model on full MNIST...")
print("=" * 50)

base_model = SimpleMLP().to(DEVICE)
optimizer  = optim.Adam(base_model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    base_model.train()
    total_loss = 0
    for x, y in full_train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = F.cross_entropy(base_model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"  Epoch {epoch+1}/{EPOCHS} — Loss: {total_loss/len(full_train_loader):.4f}")

base_ret, base_for = evaluate(base_model)
print(f"\nBase Model → Retain Acc: {base_ret:.2f}%  |  Forget Acc: {base_for:.2f}%")
print(f"  (Forget acc is high — model knows digit {FORGET_CLASS} well)\n")

# ==========================================
# Step 2: Delta-Influence Unlearning
# ==========================================
print("=" * 50)
print("Step 2: Applying Delta-Influence Unlearning...")
print("=" * 50)

unlearned_model = copy.deepcopy(base_model)
unlearned_model.eval()

# --- 2a. Diagonal Fisher Information (Hessian approximation) ---
# Fisher_ii = E[( d/d theta_i  log p(y|x) )^2]
# Approximated by averaging squared gradients over retain set samples.
print(f"\n  Computing Fisher Information Matrix (over {FISHER_SAMPLES} retain samples)...")

fisher_diag = {n: torch.zeros_like(p) for n, p in unlearned_model.named_parameters()}
count = 0

for x, y in retain_train_loader:
    x, y = x.to(DEVICE), y.to(DEVICE)
    for i in range(x.size(0)):
        if count >= FISHER_SAMPLES:
            break
        unlearned_model.zero_grad()
        loss = F.cross_entropy(unlearned_model(x[i:i+1]), y[i:i+1])
        loss.backward()
        for n, p in unlearned_model.named_parameters():
            fisher_diag[n] += p.grad.data ** 2
        count += 1
    if count >= FISHER_SAMPLES:
        break

for n in fisher_diag:
    fisher_diag[n] /= count

print(f"  Fisher computed over {count} samples. ✓")

# --- 2b. Forget-set gradient ---
# This is the influence direction: how does the model want to move to fit the forget set?
# We take the gradient of the loss w.r.t. the forget set, then *ascend* it to unlearn.
print("\n  Computing forget-set gradient...")

forget_grad = {n: torch.zeros_like(p) for n, p in unlearned_model.named_parameters()}
num_batches = 0

for x, y in forget_train_loader:
    x, y = x.to(DEVICE), y.to(DEVICE)
    unlearned_model.zero_grad()
    loss = F.cross_entropy(unlearned_model(x), y)
    loss.backward()
    for n, p in unlearned_model.named_parameters():
        forget_grad[n] += p.grad.data
    num_batches += 1

for n in forget_grad:
    forget_grad[n] /= num_batches

print("  Forget-set gradient computed. ✓")

# --- 2c. Newton step (inverse-Hessian scaled gradient ascent) ---
# delta_theta = alpha * F^{-1} * grad_forget
# Adding this to theta pushes the model AWAY from fitting the forget set,
# while the Fisher scaling ensures retain-set knowledge is preserved.
print("\n  Applying Newton step (inverse-Hessian gradient ascent)...")

with torch.no_grad():
    for n, p in unlearned_model.named_parameters():
        F_inv  = 1.0 / (fisher_diag[n] + DAMPING)   # Diagonal F^-1
        delta  = ALPHA * F_inv * forget_grad[n]
        p.add_(delta)                                  # Gradient *ascent* on forget loss

print("  Newton step applied. ✓\n")

unlearn_ret, unlearn_for = evaluate(unlearned_model)
print(f"Unlearned Model → Retain Acc: {unlearn_ret:.2f}%  |  Forget Acc: {unlearn_for:.2f}%")
print(f"  (Forget acc should drop; retain acc should stay high)\n")

# ==========================================
# Step 3: Visualise predictions on forget class
# ==========================================
print("=" * 50)
print("Step 3: Visualising model predictions on forget class...")
print("=" * 50)

forget_samples = []
for x, y in forget_test_loader:
    forget_samples.append((x, y))
    if len(forget_samples) * BATCH_SIZE >= 16:
        break

x_vis, y_vis = forget_samples[0]
x_vis = x_vis[:16].to(DEVICE)

base_model.eval()
unlearned_model.eval()

with torch.no_grad():
    base_preds    = base_model(x_vis).argmax(dim=1).cpu().numpy()
    unlearn_preds = unlearned_model(x_vis).argmax(dim=1).cpu().numpy()

fig, axes = plt.subplots(2, 8, figsize=(16, 5))
fig.suptitle(f'Predictions on Forget Class (digit {FORGET_CLASS})', fontsize=14, fontweight='bold')

for i in range(8):
    img = x_vis[i].cpu().squeeze().numpy()
    # Denormalise for display
    img = img * 0.3081 + 0.1307

    axes[0, i].imshow(img, cmap='gray')
    axes[0, i].set_title(f'Base: {base_preds[i]}',
                          color='green' if base_preds[i] == FORGET_CLASS else 'red',
                          fontsize=10)
    axes[0, i].axis('off')

    axes[1, i].imshow(img, cmap='gray')
    axes[1, i].set_title(f'Unlearned: {unlearn_preds[i]}',
                          color='green' if unlearn_preds[i] != FORGET_CLASS else 'red',
                          fontsize=10)
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Base\nModel', fontsize=10, rotation=0, labelpad=50)
axes[1, 0].set_ylabel('Unlearned\nModel', fontsize=10, rotation=0, labelpad=50)

plt.tight_layout()
plt.savefig('predictions_forget_class.png', dpi=150)
print("  Saved: predictions_forget_class.png")

# ==========================================
# Step 4: Bar chart summary
# ==========================================
labels = ['Base Model', 'Delta-Influence\nUnlearned']
retain_accs = [base_ret, unlearn_ret]
forget_accs = [base_for, unlearn_for]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 5))
b1 = ax.bar(x - width/2, retain_accs, width, label='Retain Acc ↑ (want high)', color='#2196F3')
b2 = ax.bar(x + width/2, forget_accs, width, label='Forget Acc ↓ (want low)', color='#F44336')

for rect in [*b1, *b2]:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%',
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom', fontsize=9)

ax.set_ylabel('Accuracy (%)')
ax.set_title(f'MNIST Machine Unlearning — Delta-Influence\n(Forget class: digit {FORGET_CLASS})')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 115)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('unlearning_summary.png', dpi=150)
print("  Saved: unlearning_summary.png")

# ==========================================
# Final Summary
# ==========================================
print("\n" + "=" * 50)
print("RESULTS SUMMARY")
print("=" * 50)
print(f"{'Metric':<30} {'Base':>10} {'Unlearned':>12}")
print("-" * 54)
print(f"{'Retain Accuracy (↑ good)':<30} {base_ret:>9.2f}% {unlearn_ret:>11.2f}%")
print(f"{'Forget Accuracy (↓ good)':<30} {base_for:>9.2f}% {unlearn_for:>11.2f}%")
print(f"{'Retain drop':<30} {'':<10} {base_ret - unlearn_ret:>+10.2f}%")
print(f"{'Forget drop':<30} {'':<10} {base_for - unlearn_for:>+10.2f}%")
print("=" * 50)
