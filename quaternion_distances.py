# -------------------------------------------------------------------
# Copyright (C) 2020 Università degli studi di Milano-Bicocca, iralab
# Author: Daniele Cattaneo (d.cattaneo10@campus.unimib.it)
# Released under Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# http://creativecommons.org/licenses/by-nc-sa/4.0/
# -------------------------------------------------------------------
# based on https://github.com/LvXudong-HIT/LCCNet/quaternion.py

import torch


def quatmultiply(q, r, device=None):
    """Hamilton product q ⊗ r in scalar-first (w, x, y, z) order."""
    w, x, y, z = q.unbind(-1)
    a, b, c, d = r.unbind(-1)
    return torch.stack((w*a - x*b - y*c - z*d,
                        w*b + x*a + y*d - z*c,
                        w*c - x*d + y*a + z*b,
                        w*d + x*c - y*b + z*a), dim=-1)


def quatinv(q):
    """Conjugate of a unit quaternion."""
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quaternion_distance(q, r, device=None):
    """Equations (7)–(8). Shortest rotation angle in radians, invariant to q ↔ -q."""
    relative = quatmultiply(q, quatinv(r))
    return 2 * torch.atan2(relative[..., 1:].norm(dim=-1), relative[..., 0].abs())
