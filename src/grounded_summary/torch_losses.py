"""Optional differentiable loss; requires the training extra, no trainer included."""

import torch
import torch.nn.functional as F


def representation_kd_loss(student_states, teacher_states, projection, mask=None):
    """Stop teacher gradients while allowing a learned projection to update.

    states are [anchors, width]. For frozen maps set projection parameters'
    requires_grad=False. Inputs must already be gathered at matching text ends.
    """
    if student_states.ndim != 2 or teacher_states.ndim != 2:
        raise ValueError("Expected anchor matrices")
    if student_states.shape[0] != teacher_states.shape[0]:
        raise ValueError("Unpaired anchors")
    # Do not put projection under no_grad: it can be a trainable mapping.
    mapped_teacher = projection(teacher_states.detach())
    if mapped_teacher.shape != student_states.shape:
        raise ValueError("Projected teacher and student shapes differ")
    # Accumulate cosine/norms in float32 for fp16/bfloat16 activation caches.
    student_states, mapped_teacher = student_states.float(), mapped_teacher.float()
    if not torch.isfinite(student_states).all() or not torch.isfinite(mapped_teacher).all():
        raise ValueError("Nonfinite representation state")
    valid = (student_states.norm(dim=-1) > 1e-8) & (mapped_teacher.norm(dim=-1) > 1e-8)
    if mask is not None:
        if mask.shape != valid.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be one boolean per anchor")
        valid = valid & mask
    if not bool(valid.any()):
        raise ValueError("No valid aligned anchors")
    return (1.0 - F.cosine_similarity(student_states[valid], mapped_teacher[valid], dim=-1)).mean()
