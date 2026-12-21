from torch import nn

from quaternion_distances import quaternion_distance


class CombinedLoss(nn.Module):
    """Equations (7)–(10), with the original sum over the three translation axes."""

    def __init__(self):
        super().__init__()
        self.transl_loss = nn.SmoothL1Loss(reduction="none")

    def forward(self, target_transl, target_rot, transl_err, rot_err):
        translation = self.transl_loss(transl_err, target_transl).sum(dim=-1).mean()
        rotation = quaternion_distance(rot_err, target_rot).mean()
        return {"total_loss": translation + rotation, "transl_loss": translation,
                "rot_loss": rotation}
