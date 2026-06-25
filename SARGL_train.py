import os
import math
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score,
)

from deep_model_final import SocialBotDetectionModel

# =====================================================
# Config
# =====================================================
class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = 1e-4
    weight_decay = 1e-4
    epochs = 100
    patience = 30
    warmup_epochs = 15
    grad_clip_norm = 1.0

    # SSL loss weight
    ssl_lambda_max = 0.7
    ssl_warmup = 20

    # Augmentation
    mask_ratio = 0.2
    edge_mask_ratio = 0.15
    temperature = 0.5

    # Model architecture
    hidden_dim = 384
    emb_dim = 192
    ema_momentum = 0.996
    dropout = 0.2
    num_graph_layers = 3

    # Loss weights
    relation_weight = 0.05
    align_weight = 0.05

    # Classification
    label_smoothing = 0.1
    use_class_weight = True

    save_path = "best_model_fixed.pt"


cfg = Config()
device = torch.device(cfg.device)

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'


# =====================================================
# Cosine SSL Scheduler
# =====================================================
def get_ssl_weight(epoch):
    if epoch < cfg.ssl_warmup:
        return 0.0
    progress = (epoch - cfg.ssl_warmup) / (cfg.epochs - cfg.ssl_warmup)
    return cfg.ssl_lambda_max * 0.5 * (1 - math.cos(math.pi * progress))


# =====================================================
# Data Loading
# =====================================================
def load_data_partial():
    edge_index = torch.load("edge_index.pt")
    labels = torch.load("label.pt")
    train_mask = torch.load("train_mask.pt")
    val_mask = torch.load("val_mask.pt")
    test_mask = torch.load("test_mask.pt")

    feat_bool = torch.load("bool.pt").float()
    feat_num = torch.load("numeric.pt").float()
    feat_tweet = torch.load("tweet.pt").float()
    desc_emb = torch.load("description.pt").float()

    feat_list = [feat_bool, feat_num, feat_tweet]
    implicit_edge_index = torch.load("implicit_edge.pt")

    return (
        feat_list,
        desc_emb,
        edge_index,
        implicit_edge_index,
        labels,
        train_mask,
        val_mask,
        test_mask,
    )


# =====================================================
# Evaluation
# =====================================================
@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    feat_list, desc, edge_index, implicit_edge, labels, *_ = data

    logits, _, _ = model(
        feat_list,
        desc,
        edge_index,
        implicit_edge_index=implicit_edge,
        mask_ratio=0.0,
        eval_mode=True,
    )

    probs = F.softmax(logits, dim=1)
    pred = logits.argmax(dim=1)

    y_true = labels[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()
    y_prob = probs[mask, 1].cpu().numpy()

    try:
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='binary')
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        auc = roc_auc_score(y_true, y_prob)
    except:
        acc = f1 = precision = recall = auc = 0.0

    return acc, f1, precision, recall, auc

# =====================================================
# Training
# =====================================================
def train():
    data = load_data_partial()
    (
        feat_list,
        desc,
        edge_index,
        implicit_edge,
        labels,
        train_mask,
        val_mask,
        test_mask,
    ) = data

    # Move to device
    feat_list = [f.to(device) for f in feat_list]
    desc = desc.to(device)
    edge_index = edge_index.to(device)
    implicit_edge = implicit_edge.to(device)
    labels = labels.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)

    feat_dims_list = [f.shape[1] for f in feat_list]
    desc_dim = desc.size(-1)  # last dimension (D)

    if cfg.use_class_weight:
        train_labels = labels[train_mask]
        class_counts = torch.bincount(train_labels)
        class_weight = 1.0 / class_counts.float()
        class_weight = class_weight / class_weight.sum() * len(class_counts)
        class_weight = class_weight.to(device)
    else:
        class_weight = None

    data_tuple = (
        feat_list,
        desc,
        edge_index,
        implicit_edge,
        labels,
        train_mask,
        val_mask,
        test_mask,
    )

    num_classes = int(labels.max().item()) + 1

    model = SocialBotDetectionModel(
        feat_dims_list=feat_dims_list,
        desc_dim=desc_dim,
        hidden_dim=cfg.hidden_dim,
        emb_dim=cfg.emb_dim,
        num_classes=num_classes,
        ema_momentum=cfg.ema_momentum,
        align_weight=cfg.align_weight,
        edge_mask_ratio=cfg.edge_mask_ratio,
        relation_weight=cfg.relation_weight,
        temperature=cfg.temperature,
        dropout=cfg.dropout,
        num_graph_layers=cfg.num_graph_layers
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        else:
            progress = (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_acc = 0.0
    patience_cnt = 0

    for epoch in range(cfg.epochs):
        model.train()

        try:
            logits, ssl_loss, _ = model(
                feat_list,
                desc,
                edge_index,
                implicit_edge_index=implicit_edge,
                mask_ratio=cfg.mask_ratio,
                eval_mode=False,
            )

            cls_loss = F.cross_entropy(
                logits[train_mask],
                labels[train_mask],
                weight=class_weight,
                label_smoothing=cfg.label_smoothing,
            )

            ssl_weight = get_ssl_weight(epoch)
            total_loss = cls_loss + ssl_weight * ssl_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            model.update_target_network()

            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1:03d}/{cfg.epochs} | "
                  f"Loss: {total_loss.item():.4f} "
                  f"(Cls: {cls_loss.item():.4f}, SSL: {ssl_loss.item():.4f} w={ssl_weight:.2f}) | "
                  f"LR: {current_lr:.2e}")

            val_acc, val_f1, val_prec, val_rec, val_auc = evaluate(model, data_tuple, val_mask)
            print(f"  Val: Acc={val_acc:.4f}, F1={val_f1:.4f}, "
                  f"Prec={val_prec:.4f}, Rec={val_rec:.4f}, AUC={val_auc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_cnt = 0
                torch.save(model.state_dict(), cfg.save_path)
                print(f"  → New best model saved! Val Acc: {val_acc:.4f}")
            else:
                patience_cnt += 1

            if patience_cnt >= cfg.patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break

        except Exception as e:
            print(f"Error during training epoch {epoch}: {str(e)}")
            import traceback
            traceback.print_exc()
            break

    # Final testing
    print("\nLoading best model for final evaluation...")
    try:
        model.load_state_dict(torch.load(cfg.save_path, map_location=device))
        test_acc, test_f1, test_prec, test_rec, test_auc = evaluate(
            model, data_tuple, test_mask
        )

        print("\n" + "="*50)
        print("Final Test Results")
        print("="*50)
        print(f"Accuracy   = {test_acc:.4f}")
        print(f"F1 Score   = {test_f1:.4f}")
        print(f"Precision  = {test_prec:.4f}")
        print(f"Recall     = {test_rec:.4f}")
        print(f"AUC        = {test_auc:.4f}")
        print("="*50)
    except Exception as e:
        print(f"Error during testing: {str(e)}")


# =====================================================
# Main
# =====================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    train()