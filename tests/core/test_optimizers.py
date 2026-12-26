"""``core.optimizers`` builds what the config names, and decays what it should.

The split matters more than it looks: a weight-decay coefficient is only
comparable to a published one if it is applied the decoupled way (AdamW) and
only to the tensors the convention decays. These pin both.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn


class _Tiny(nn.Module):
    """One of each parameter shape the split has to tell apart."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 2, kernel_size=3)  # weight 5-D, bias 1-D
        self.norm = nn.InstanceNorm3d(2, affine=True)  # weight/bias 1-D
        # 2-D and so indistinguishable from a weight matrix by shape alone.
        self.table = nn.Parameter(torch.ones(4, 4))


class _TinyDeclaring(_Tiny):
    """A model that names its bias-like table, the timm/Swin convention."""

    @staticmethod
    def no_weight_decay() -> set[str]:
        return {"table"}


class _Wrapper(nn.Module):
    """Stands in for DDP/FSDP, which nest the model under ``.module``."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner


class TestBuildOptimizer:
    def test_default_spec_is_plain_adam_unchanged(self) -> None:
        """The defaults must reproduce the pre-weight-decay behaviour exactly."""
        from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

        opt = build_optimizer(_Tiny(), OptimizerSpec(learning_rate=1e-3))

        assert isinstance(opt, torch.optim.Adam)
        assert not isinstance(opt, torch.optim.AdamW)
        assert len(opt.param_groups) == 1
        assert opt.param_groups[0]["weight_decay"] == 0.0
        assert opt.param_groups[0]["lr"] == 1e-3

    def test_adamw_is_built_when_named(self) -> None:
        from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

        opt = build_optimizer(
            _Tiny(),
            OptimizerSpec(learning_rate=1e-3, name="adamw", weight_decay=0.1),
        )

        assert isinstance(opt, torch.optim.AdamW)

    def test_unknown_name_raises_rather_than_training_unregularised(self) -> None:
        from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

        with pytest.raises(ValueError, match="Unsupported optimizer type"):
            build_optimizer(_Tiny(), OptimizerSpec(learning_rate=1e-3, name="nope"))

    def test_adam_with_decay_warns_that_it_is_coupled(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

        with caplog.at_level("WARNING"):
            build_optimizer(
                _Tiny(),
                OptimizerSpec(learning_rate=1e-3, name="adam", weight_decay=0.1),
            )

        assert "COUPLED" in caplog.text


class TestSplitDecayGroups:
    def test_zero_decay_keeps_a_single_group(self) -> None:
        from spectro_nn.core.optimizers import split_decay_groups

        groups = split_decay_groups(_Tiny(), 0.0)

        assert len(groups) == 1
        assert groups[0]["weight_decay"] == 0.0

    def test_split_disabled_decays_everything_in_one_group(self) -> None:
        from spectro_nn.core.optimizers import split_decay_groups

        model = _Tiny()
        groups = split_decay_groups(model, 0.1, skip_norm_and_bias=False)

        assert len(groups) == 1
        assert groups[0]["weight_decay"] == 0.1
        assert len(groups[0]["params"]) == len(list(model.parameters()))

    def test_one_dimensional_params_are_exempt(self) -> None:
        """Norm gains and biases are 1-D; decaying them rescales the layer."""
        from spectro_nn.core.optimizers import split_decay_groups

        model = _Tiny()
        decayed, undecayed = split_decay_groups(model, 0.1)

        assert decayed["weight_decay"] == 0.1
        assert undecayed["weight_decay"] == 0.0
        # conv.weight (5-D) and table (2-D) are decayed; the three 1-D
        # tensors — conv.bias, norm.weight, norm.bias — are not.
        assert {p.ndim for p in decayed["params"]} == {5, 2}
        assert {p.ndim for p in undecayed["params"]} == {1}
        assert len(undecayed["params"]) == 3

    def test_model_declared_names_are_exempt_despite_being_2d(self) -> None:
        from spectro_nn.core.optimizers import split_decay_groups

        decayed, undecayed = split_decay_groups(_TinyDeclaring(), 0.1)

        assert {p.ndim for p in decayed["params"]} == {5}
        assert any(p.ndim == 2 for p in undecayed["params"])

    def test_declared_names_survive_a_ddp_wrapper_prefix(self) -> None:
        """Under DDP the name is ``module.table``; suffix matching must hold."""
        from spectro_nn.core.optimizers import split_decay_groups

        decayed, undecayed = split_decay_groups(_Wrapper(_TinyDeclaring()), 0.1)

        assert {p.ndim for p in decayed["params"]} == {5}
        assert any(p.ndim == 2 for p in undecayed["params"])

    def test_frozen_params_are_left_out_entirely(self) -> None:
        from spectro_nn.core.optimizers import split_decay_groups

        model = _Tiny()
        model.conv.weight.requires_grad_(False)
        decayed, _ = split_decay_groups(model, 0.1)

        assert all(p.ndim != 5 for p in decayed["params"])


class TestDecayActuallyApplies:
    def test_adamw_shrinks_decayed_weights_and_spares_exempt_ones(self) -> None:
        """On a zero gradient AdamW's step is pure decay: p <- p(1 - lr*wd).

        This is the behavioural check behind the group split — that the
        exempt group is genuinely untouched, not merely labelled.
        """
        from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

        model = _Tiny()
        with torch.no_grad():
            model.table.fill_(1.0)
            model.norm.weight.fill_(1.0)

        opt = build_optimizer(
            model,
            OptimizerSpec(learning_rate=0.1, name="adamw", weight_decay=0.5),
        )
        for param in model.parameters():
            param.grad = torch.zeros_like(param)
        opt.step()

        # table is 2-D and undeclared here, so it is in the decayed group.
        assert model.table.detach().allclose(torch.full((4, 4), 0.95))
        # norm.weight is 1-D, so it is exempt and must not have moved.
        assert model.norm.weight.detach().allclose(torch.ones(2))


class TestWeightNorm:
    def test_matches_the_l2_norm_over_trainable_params(self) -> None:
        from spectro_nn.core.optimizers import weight_norm

        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.5)  # four entries of 0.5 -> sqrt(4*0.25) = 1.0

        assert weight_norm(model) == pytest.approx(1.0)

    def test_frozen_params_do_not_count(self) -> None:
        from spectro_nn.core.optimizers import weight_norm

        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.5)
        model.weight.requires_grad_(False)

        assert weight_norm(model) == pytest.approx(0.0)


class TestRealModelExemptions:
    """The declared exemption has to hold on the model it was written for."""

    def test_swinir_position_bias_table_is_never_decayed(self) -> None:
        from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D
        from spectro_nn.core.optimizers import split_decay_groups

        model = SwinIR3D(
            img_size=(8, 8, 8),
            in_chans=1,
            out_chans=1,
            embed_dim=8,
            depths=[1],
            num_heads=[1],
            window_size=(2, 2, 2),
        )
        by_name = dict(model.named_parameters())
        tables = [n for n in by_name if n.endswith("relative_position_bias_table")]
        assert tables, "model no longer has the table this exemption is about"
        # 2-D, so the dimensionality rule alone would decay it.
        assert all(by_name[n].ndim == 2 for n in tables)

        _, undecayed = split_decay_groups(model, 0.1)
        exempt = {id(p) for p in undecayed["params"]}

        assert all(id(by_name[n]) in exempt for n in tables)
