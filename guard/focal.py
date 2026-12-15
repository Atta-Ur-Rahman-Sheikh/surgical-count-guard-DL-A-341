import torch

class FocalBCE(torch.nn.Module):
    """Soft-target focal modulation with the original detection loss reduction."""
    def forward(self, logits, target):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = logits.sigmoid()
        pt = target*p + (1-target)*(1-p)
        return loss*(1-pt).square()


def install_focal(trainer):
    from ultralytics.utils.torch_utils import unwrap_model
    net = unwrap_model(trainer.model)
    net.criterion = net.init_criterion()
    assert isinstance(net.criterion.bce, torch.nn.BCEWithLogitsLoss)
    net.criterion.bce = FocalBCE()
    trainer.cg_focal_installed = True
