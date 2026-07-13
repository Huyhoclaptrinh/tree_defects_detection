import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss helps address class imbalance by down-weighting well-classified examples 
    and focusing on the hard misclassified examples.
    """
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def calculate_accuracy(logits, labels):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels)
    return correct.float().mean()

def validate(model, val_loader, criterion_species, criterion_health, device):
    """Runs validation with unknown labels (< 0) excluded from both loss and
    metrics. Returns (loss, species_acc, health_acc, health_macro_f1).
    Macro-F1 weights each health class equally, so the score can't be
    inflated by just predicting the majority class."""
    from sklearn.metrics import f1_score
    model.eval()
    val_loss = 0
    spec_correct, spec_total = 0, 0
    heal_correct, heal_total = 0, 0
    heal_preds_all, heal_labels_all = [], []

    with torch.no_grad():
        for rgb, thermal, spec_labels, heal_labels in val_loader:
            rgb, thermal = rgb.to(device), thermal.to(device)
            spec_labels, heal_labels = spec_labels.to(device), heal_labels.to(device)

            spec_logits, heal_logits = model(rgb, thermal)

            # Unknown / out-of-bounds labels are excluded per task
            mask_spec = (spec_labels >= 0) & (spec_labels < spec_logits.shape[1])
            mask_heal = (heal_labels >= 0) & (heal_labels < heal_logits.shape[1])

            loss_s = torch.tensor(0.0, device=device)
            if mask_spec.any():
                loss_s = criterion_species(spec_logits[mask_spec], spec_labels[mask_spec])
                preds = torch.argmax(spec_logits[mask_spec], dim=1)
                spec_correct += (preds == spec_labels[mask_spec]).sum().item()
                spec_total += mask_spec.sum().item()

            loss_h = torch.tensor(0.0, device=device)
            if mask_heal.any():
                loss_h = criterion_health(heal_logits[mask_heal], heal_labels[mask_heal])
                preds = torch.argmax(heal_logits[mask_heal], dim=1)
                heal_correct += (preds == heal_labels[mask_heal]).sum().item()
                heal_total += mask_heal.sum().item()
                heal_preds_all.extend(preds.cpu().tolist())
                heal_labels_all.extend(heal_labels[mask_heal].cpu().tolist())

            val_loss += (loss_s + loss_h).item()

    num_batches = max(len(val_loader), 1)
    spec_acc = spec_correct / spec_total if spec_total else 0.0
    heal_acc = heal_correct / heal_total if heal_total else 0.0
    heal_f1 = f1_score(heal_labels_all, heal_preds_all, average='macro') if heal_labels_all else 0.0
    return val_loss / num_batches, spec_acc, heal_acc, heal_f1

def analyze_errors(model, val_loader, device):
    model.eval()
    errors = []

    with torch.no_grad():
        for rgb, thermal, spec_labels, heal_labels in val_loader:
            rgb, thermal = rgb.to(device), thermal.to(device)
            spec_labels, heal_labels = spec_labels.to(device), heal_labels.to(device)

            spec_logits, heal_logits = model(rgb, thermal)

            pred_spec = torch.argmax(spec_logits, dim=1)
            pred_heal = torch.argmax(heal_logits, dim=1)

            # A sample is an error only on tasks where it has a real label
            spec_wrong = (pred_spec != spec_labels) & (spec_labels >= 0)
            heal_wrong = (pred_heal != heal_labels) & (heal_labels >= 0)
            mask = spec_wrong | heal_wrong

            if mask.any():
                errors.append({
                    'rgb': rgb[mask].cpu(),
                    'pred_spec': pred_spec[mask].cpu(),
                    'gt_spec': spec_labels[mask].cpu(),
                    'pred_heal': pred_heal[mask].cpu(),
                    'gt_heal': heal_labels[mask].cpu()
                })
    return errors
