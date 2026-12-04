"""Gradient checks execute only when the optional training runtime is installed."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional PyTorch runtime not installed")
class GradientTests(unittest.TestCase):
    def test_teacher_frozen_student_and_projection_receive_gradients(self):
        import torch
        from grounded_summary.torch_losses import representation_kd_loss

        torch.manual_seed(7)
        student = torch.randn(6, 3, requires_grad=True)
        teacher = torch.randn(6, 5, requires_grad=True)
        projection = torch.nn.Linear(5, 3)
        representation_kd_loss(student, teacher, projection).backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().sum().item(), 0)
        self.assertGreater(projection.weight.grad.abs().sum().item(), 0)

    def test_frozen_projection_blocks_map_gradient_only(self):
        import torch
        from grounded_summary.torch_losses import representation_kd_loss

        student = torch.randn(6, 3, requires_grad=True)
        teacher = torch.randn(6, 5, requires_grad=True)
        projection = torch.nn.Linear(5, 3)
        projection.requires_grad_(False)
        representation_kd_loss(student, teacher, projection).backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(projection.weight.grad)
        self.assertIsNotNone(student.grad)
