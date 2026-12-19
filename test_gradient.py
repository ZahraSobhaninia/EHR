import torch
import torch.nn as nn

torch.manual_seed(0)

shared = nn.Linear(4, 4)
head_car = nn.Linear(4, 1)
head_mortality = nn.Linear(4, 1)

x = torch.randn(8, 4)
y_car = torch.randint(0, 2, (8, 1)).float()
y_mortality = torch.randint(0, 2, (8, 1)).float()

bce = nn.BCEWithLogitsLoss()

def run_and_get_shared_grad(weight_car, weight_mortality):
    shared.zero_grad()
    feat = shared(x)
    loss_car = bce(head_car(feat), y_car)
    loss_mortality = bce(head_mortality(feat), y_mortality)
    total = weight_car * loss_car + weight_mortality * loss_mortality
    total.backward()
    return shared.weight.grad.norm().item()

grad_unweighted = run_and_get_shared_grad(1.0, 1.0)
grad_weighted = run_and_get_shared_grad(0.3, 1.0)

print(f"grad norm, unweighted (CAR=1.0): {grad_unweighted:.4f}")
print(f"grad norm, LQ-weighted (CAR=0.3): {grad_weighted:.4f}")

assert grad_weighted < grad_unweighted, "FAIL: lower weight should give smaller gradient!"
print("GRADIENT TEST PASSED: weighting actually changes CAR's contribution to the shared encoder.")
