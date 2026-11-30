import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
def count_active_weights(model):
    count = 0
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            count += layer.weight.detach().count_nonzero().item()
    return int(count)
def evaluate_accuracy(model, images_np, labels_np, device, batch_size=256):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(labels_np), batch_size):
            images = torch.from_numpy(images_np[start:start + batch_size]).to(
                device, non_blocking=True
            )
            images = images.permute(0, 3, 1, 2).float() / 255.0
            scores = model(images).view(-1)
            predictions = torch.where(scores >= 0, 1, -1).cpu().numpy()
            correct += np.sum(
                predictions == labels_np[start:start + batch_size]
            )
    return correct / len(labels_np)
def create_weight_masks(model):
    masks = {}
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            masks[name] = torch.ones_like(layer.weight, dtype=torch.bool)
    return masks
def apply_weight_shrinkage(
    model, masks, learning_rate, conv_shrinkage, fc_shrinkage, use_shrinkage
):
    layers = dict(model.named_modules())
    linear_names = [
        name for name, layer in layers.items() if isinstance(layer, nn.Linear)
    ]
    last_linear = linear_names[-1] if linear_names else None
    with torch.no_grad():
        for name, mask in masks.items():
            layer = layers[name]
            weight = layer.weight
            if use_shrinkage:
                if isinstance(layer, nn.Conv2d):
                    amount = learning_rate * conv_shrinkage
                elif name == last_linear:
                    amount = 2.0 * learning_rate * fc_shrinkage
                else:
                    amount = learning_rate * fc_shrinkage
                if amount > 0:
                    shrunk = weight.sign() * torch.clamp(
                        weight.abs() - amount, min=0.0
                    )
                    weight.copy_(shrunk)
            weight.mul_(mask)
def update_masks_and_cascade(model, masks):
    layers = dict(model.named_modules())
    with torch.no_grad():
        for name, mask in masks.items():
            weight = layers[name].weight
            mask[weight == 0] = False
            weight.mul_(mask)
        linear_names = [
            name for name, layer in layers.items() if isinstance(layer, nn.Linear)
        ]
        for i in range(len(linear_names) - 1, 0, -1):
            current_mask = masks[linear_names[i]]
            previous_layer = layers[linear_names[i - 1]]
            previous_mask = masks[linear_names[i - 1]]
            inactive_units = ~current_mask.any(dim=0)
            if not inactive_units.any():
                continue
            previous_mask[inactive_units, :] = False
            previous_layer.weight[inactive_units, :] = 0
            if previous_layer.bias is not None:
                previous_layer.bias[inactive_units] = 0
def prune_by_taylor_score(model, masks, taylor_ema_scores, target_k):
    layers = dict(model.named_modules())
    linear_names = [
        name for name, layer in layers.items() if isinstance(layer, nn.Linear)
    ]
    last_linear = linear_names[-1] if linear_names else None
    with torch.no_grad():
        scores_by_layer = {}
        active_scores = []
        for name, mask in masks.items():
            if name == last_linear:
                continue
            weight = layers[name].weight
            scores = taylor_ema_scores[name] + 1e-3 * weight.abs()
            scores_by_layer[name] = scores
            scores_in_use = scores[mask]
            if scores_in_use.numel():
                active_scores.append(scores_in_use)
        if not active_scores:
            return
        all_scores = torch.cat(active_scores)
        current_count = all_scores.numel()
        if current_count <= target_k:
            return
        threshold = torch.kthvalue(
            all_scores, current_count - target_k
        ).values.item()
        for name, mask in masks.items():
            if name == last_linear:
                continue
            remove = mask & (scores_by_layer[name] <= threshold)
            mask[remove] = False
            layers[name].weight.mul_(mask)
    update_masks_and_cascade(model, masks)
def train_one_epoch(
    model,
    teacher,
    x_train,
    y_train,
    optimizer,
    masks,
    taylor_ema_scores,
    device,
    rng,
    batch_size,
    learning_rate,
    conv_shrinkage,
    fc_shrinkage,
    use_shrinkage,
    kd_alpha=0.6,
):
    model.train()
    teacher.eval()
    layers = dict(model.named_modules())
    order = rng.permutation(len(y_train))
    num_batches = (len(order) + batch_size - 1) // batch_size
    for batch_no, start in enumerate(range(0, len(order), batch_size), start=1):
        indices = order[start:start + batch_size]
        images = torch.from_numpy(x_train[indices]).to(
            device, non_blocking=True
        )
        images = images.permute(0, 3, 1, 2).float() / 255.0
        if rng.random() < 0.5:
            images = torch.flip(images, dims=[3])
        labels = torch.from_numpy(y_train[indices]).to(
            device, non_blocking=True
        ).float()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_scores = teacher(images).view(-1)
        student_scores = model(images).view(-1)
        hinge_loss = torch.clamp(
            1.0 - labels * student_scores, min=0.0
        ).mean()
        distill_loss = F.smooth_l1_loss(student_scores, teacher_scores)
        loss = (1.0 - kd_alpha) * hinge_loss + kd_alpha * distill_loss
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with torch.no_grad():
            for name in masks:
                weight = layers[name].weight
                if weight.grad is not None:
                    sensitivity = (weight.detach() * weight.grad.detach()).abs()
                    taylor_ema_scores[name].mul_(0.9).add_(sensitivity, alpha=0.1)
        optimizer.step()
        if batch_no % 300 == 0 or batch_no == num_batches:
            print(
                f"    batch {batch_no}/{num_batches} | loss={loss.item():.4f}",
                flush=True,
            )
        apply_weight_shrinkage(
            model, masks, learning_rate, conv_shrinkage, fc_shrinkage, use_shrinkage
        )
def copy_model_state(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    start_time = time.time()
    time_cap = 11 * 3600
    input_path, output_path = sys.argv[1:3]
    sys.path.insert(0, input_path)
    from model import GenderInception
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Loading dataset...", flush=True)
    with np.load(os.path.join(input_path, "train.npz")) as data:
        x_train, y_train = data["x"], data["y"]
    with np.load(os.path.join(input_path, "public_test.npz")) as data:
        x_val, y_val = data["x"], data["y"]
    model = GenderInception()
    teacher = GenderInception()
    base_pt = os.path.join(input_path, "base_model.pt")
    if os.path.exists(base_pt):
        state = torch.load(base_pt, map_location="cpu")
        model.load_state_dict(state, strict=True)
        teacher.load_state_dict(state, strict=True)
    model = model.to(device)
    teacher = teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    masks = create_weight_masks(model)
    taylor_ema_scores = {
        name: torch.zeros_like(mask, dtype=torch.float32)
        for name, mask in masks.items()
    }
    total_weights = count_active_weights(model)
    print(
        f"Loaded {len(y_train)} train, {len(y_val)} val images | K_init={total_weights}",
        flush=True,
    )
    batch_size = 128
    accuracy_gate = 0.9735
    rng = np.random.default_rng(42)
    best_weight_count = total_weights
    best_state = copy_model_state(model)
    best_masks = {name: mask.clone() for name, mask in masks.items()}
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01, momentum=0.9
    )
    for ep in range(1, 4):
        if time.time() - start_time > time_cap:
            break
        use_shrinkage = ep >= 2
        train_one_epoch(
            model, teacher, x_train, y_train, optimizer, masks, taylor_ema_scores,
            device, rng, batch_size, learning_rate=0.01,
            conv_shrinkage=4e-4, fc_shrinkage=1.5e-3,
            use_shrinkage=use_shrinkage, kd_alpha=0.5,
        )
        if use_shrinkage:
            update_masks_and_cascade(model, masks)
        val_acc = evaluate_accuracy(model, x_val, y_val, device)
        current_weight_count = count_active_weights(model)
        print(
            f"[Phase 1 | Ep {ep:02d}] "
            f"val_acc={val_acc:.4f} | K={current_weight_count}"
        )
        if val_acc >= accuracy_gate and current_weight_count <= best_weight_count:
            best_weight_count = current_weight_count
            best_state = copy_model_state(model)
            best_masks = {name: mask.clone() for name, mask in masks.items()}
    n_cubic = 7
    cubic_part = [
        0.990 + (0.40 - 0.990) * ((1.0 - i / n_cubic) ** 3)
        for i in range(1, n_cubic + 1)
    ]
    tail_part = [0.992, 0.994, 0.996, 0.9975, 0.9985]
    schedule = cubic_part + tail_part
    for stage, sparsity in enumerate(schedule, start=1):
        if time.time() - start_time > time_cap:
            break
        target_k = max(25000, int(total_weights * (1.0 - sparsity)))
        prune_by_taylor_score(model, masks, taylor_ema_scores, target_k)
        print(
            f"[Stage {stage:02d}/{len(schedule)} | Sparsity {sparsity * 100:.2f}%] "
            f"K={count_active_weights(model)}"
        )
        if sparsity < 0.95:
            finetune_lr, finetune_epochs = 5e-4, 2
        elif sparsity < 0.992:
            finetune_lr, finetune_epochs = 3e-4, 2
        else:
            finetune_lr, finetune_epochs = 2e-4, 3
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=finetune_lr, weight_decay=0.0
        )
        passed = False
        for finetune_epoch in range(1, finetune_epochs + 1):
            if time.time() - start_time > time_cap:
                break
            train_one_epoch(
                model, teacher, x_train, y_train, optimizer, masks, taylor_ema_scores,
                device, rng, batch_size, learning_rate=finetune_lr,
                conv_shrinkage=3e-5, fc_shrinkage=8e-5,
                use_shrinkage=True, kd_alpha=0.65,
            )
            update_masks_and_cascade(model, masks)
            val_acc = evaluate_accuracy(model, x_val, y_val, device)
            current_weight_count = count_active_weights(model)
            print(
                f"  [Stage {stage:02d} FT {finetune_epoch}/{finetune_epochs}] "
                f"val_acc={val_acc:.4f} | K={current_weight_count}"
            )
            if val_acc >= accuracy_gate:
                passed = True
                if current_weight_count <= best_weight_count:
                    best_weight_count = current_weight_count
                    best_state = copy_model_state(model)
                    best_masks = {
                        name: mask.clone() for name, mask in masks.items()
                    }
        if not passed:
            for group in optimizer.param_groups:
                group["lr"] = 1e-4
            train_one_epoch(
                model, teacher, x_train, y_train, optimizer, masks, taylor_ema_scores,
                device, rng, batch_size, learning_rate=1e-4,
                conv_shrinkage=0.0, fc_shrinkage=0.0,
                use_shrinkage=False, kd_alpha=0.7,
            )
            val_acc = evaluate_accuracy(model, x_val, y_val, device)
            current_weight_count = count_active_weights(model)
            print(
                f"  [Stage {stage:02d} Recovery] "
                f"val_acc={val_acc:.4f} | K={current_weight_count}"
            )
            if val_acc >= accuracy_gate and current_weight_count <= best_weight_count:
                best_weight_count = current_weight_count
                best_state = copy_model_state(model)
                best_masks = {name: mask.clone() for name, mask in masks.items()}
            else:
                print(
                    f"Accuracy dropped below {accuracy_gate:.4f}; "
                    f"stopping pruning at best K={best_weight_count}."
                )
                break
    model.load_state_dict(
        {name: value.to(device) for name, value in best_state.items()},
        strict=True,
    )
    masks = {name: mask.to(device) for name, mask in best_masks.items()}
    polish_opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    best_acc = evaluate_accuracy(model, x_val, y_val, device)
    for ep in range(1, 3):
        if time.time() - start_time > time_cap:
            break
        train_one_epoch(
            model, teacher, x_train, y_train, polish_opt, masks, taylor_ema_scores,
            device, rng, batch_size, learning_rate=1e-4,
            conv_shrinkage=0.0, fc_shrinkage=0.0,
            use_shrinkage=False, kd_alpha=0.7,
        )
        val_acc = evaluate_accuracy(model, x_val, y_val, device)
        current_weight_count = count_active_weights(model)
        print(
            f"[Phase 3 Polish {ep}/2] "
            f"val_acc={val_acc:.4f} | K={current_weight_count}"
        )
        if val_acc >= best_acc and current_weight_count <= best_weight_count:
            best_acc = val_acc
            best_weight_count = current_weight_count
            best_state = copy_model_state(model)
    for name, value in best_state.items():
        if value.dtype.is_floating_point:
            best_state[name] = value.float()
    os.makedirs(output_path, exist_ok=True)
    torch.save(best_state, os.path.join(output_path, "sparse_model.pt"))
    print(
        f"Saved sparse_model.pt with best K={best_weight_count}, "
        f"val_acc={best_acc:.4f}"
    )
if __name__ == "__main__":
    main()
