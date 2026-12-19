import torch

def compute_weighted_loss(per_task_losses: dict, task_loss_weights: dict) -> float:
    total = 0.0
    for task, loss in per_task_losses.items():
        w = task_loss_weights.get(task, 1.0)
        total += w * loss
    return total


per_task_losses = {"CAR": 2.0, "Mortality": 1.0, "OSSI": 3.0}
task_loss_weights = {"CAR": 0.3, "Mortality": 1.0, "OSSI": 0.3}

result = compute_weighted_loss(per_task_losses, task_loss_weights)
expected = 0.3 * 2.0 + 1.0 * 1.0 + 0.3 * 3.0

assert abs(result - expected) < 1e-9, f"FAIL: {result} != {expected}"
print(f"tests 1 passed: {result} == {expected}")

result_empty = compute_weighted_loss(per_task_losses, {})
expected_old_behavior = sum(per_task_losses.values())

assert abs(result_empty - expected_old_behavior) < 1e-9, \
    f"FAIL: backward compatibility broken! {result_empty} != {expected_old_behavior}"
print(f"test 2 passed: {result_empty} == {expected_old_behavior}")

partial_weights = {"CAR": 0.3}
result_partial = compute_weighted_loss(per_task_losses, partial_weights)
expected_partial = 0.3 * 2.0 + 1.0 * 1.0 + 1.0 * 3.0

assert abs(result_partial - expected_partial) < 1e-9, f"FAIL: {result_partial} != {expected_partial}"
print(f"test 3 passed: {result_partial} == {expected_partial}")

print("ALL TESTS PASSED")
