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
    model.eval()
    val_loss = 0
    val_spec_acc = 0
    val_heal_acc = 0

    with torch.no_grad():
        for rgb, thermal, spec_labels, heal_labels in val_loader:
            rgb, thermal = rgb.to(device), thermal.to(device)
            spec_labels, heal_labels = spec_labels.to(device), heal_labels.to(device)

            spec_logits, heal_logits = model(rgb, thermal)

            # Handle potentially out-of-bounds species (for pre-train leaf mode)
            num_classes = spec_logits.shape[1]
            mask_spec = (spec_labels >= 0) & (spec_labels < num_classes)
            
            if mask_spec.any():
                loss_s = criterion_species(spec_logits[mask_spec], spec_labels[mask_spec])
                val_spec_acc += calculate_accuracy(spec_logits[mask_spec], spec_labels[mask_spec]).item()
            else:
                loss_s = torch.tensor(0.0, device=device)

            loss_h = criterion_health(heal_logits, heal_labels)
            val_loss += (loss_s + loss_h).item()
            val_heal_acc += calculate_accuracy(heal_logits, heal_labels).item()

    num_batches = len(val_loader)
    return val_loss / num_batches, val_spec_acc / num_batches, val_heal_acc / num_batches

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

            mask = (pred_spec != spec_labels) | (pred_heal != heal_labels)

            if mask.any():
                errors.append({
                    'rgb': rgb[mask].cpu(),
                    'pred_spec': pred_spec[mask].cpu(),
                    'gt_spec': spec_labels[mask].cpu(),
                    'pred_heal': pred_heal[mask].cpu(),
                    'gt_heal': heal_labels[mask].cpu()
                })
    return errors
