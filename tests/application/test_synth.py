"""``application.synth`` wires phantom, forward model and writer in one order.

The pieces have their own tests; these pin the wiring — that a corpus is
reproducible from its seed, that the splits account for every case, and that
what lands on disk is what a training run will read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


class TestSynthSpec:
    def test_defaults_are_noise_free(self) -> None:
        """The probe depends on exact invertibility; the default must give it."""
        from spectro_nn.application.synth import SynthSpec

        assert SynthSpec().noise_free is True

    def test_a_counts_level_makes_it_no_longer_invertible(self) -> None:
        from spectro_nn.application.synth import SynthSpec
        from spectro_nn.core.pvc_forward import ForwardSpec

        spec = SynthSpec(forward=ForwardSpec(counts_per_ml=100.0))

        assert spec.noise_free is False

    def test_an_unknown_timepoint_is_rejected(self) -> None:
        """Silently generating at the wrong decay stage looks entirely plausible."""
        from spectro_nn.application.synth import SynthSpec

        with pytest.raises(ValueError, match="timepoints"):
            SynthSpec(timepoints=("t99",))

    def test_meta_is_json_native(self) -> None:
        import json

        from spectro_nn.application.synth import SynthSpec

        assert json.loads(json.dumps(SynthSpec().as_meta()))["noise_free"] is True


class TestSplitSizes:
    def test_every_case_is_accounted_for(self) -> None:
        from spectro_nn.application.synth import split_sizes

        sizes = split_sizes(64, (0.7, 0.15, 0.15))

        assert sizes.train + sizes.val + sizes.test == 64

    @pytest.mark.parametrize("n", [3, 4, 7, 10, 64, 513])
    def test_val_and_test_are_never_empty(self, n: int) -> None:
        """A run with an empty val split fails late and confusingly."""
        from spectro_nn.application.synth import split_sizes

        sizes = split_sizes(n, (0.7, 0.15, 0.15))

        assert sizes.val >= 1
        assert sizes.test >= 1
        assert sizes.train >= 1

    def test_too_few_cases_raises_rather_than_emptying_train(self) -> None:
        from spectro_nn.application.synth import split_sizes

        with pytest.raises(ValueError, match="cannot be split"):
            split_sizes(2, (0.0, 0.5, 0.5))


class TestGeneratedCorpus:
    def _spec(self, **kw: object) -> object:
        from spectro_nn.application.synth import SynthSpec

        return SynthSpec(n_cases=4, shape=(24, 24, 24), **kw)  # type: ignore[arg-type]

    def test_the_same_seed_reproduces_the_same_volumes(self, tmp_path: Path) -> None:
        """A corpus that cannot be regenerated cannot be compared against."""
        from spectro_nn.application.synth import generate_cases

        left = {c.case_id: c.recon for c in generate_cases(self._spec())}  # type: ignore[arg-type]
        right = {c.case_id: c.recon for c in generate_cases(self._spec())}  # type: ignore[arg-type]

        assert left.keys() == right.keys()
        for case_id, volume in left.items():
            assert np.array_equal(volume, right[case_id])

    def test_a_different_seed_changes_the_volumes(self, tmp_path: Path) -> None:
        from spectro_nn.application.synth import generate_cases

        left = next(iter(generate_cases(self._spec())))  # type: ignore[arg-type]
        right = next(iter(generate_cases(self._spec(seed=1))))  # type: ignore[arg-type]

        assert left.case_id == right.case_id
        assert not np.array_equal(left.recon, right.recon)

    def test_timepoints_are_cycled_across_cases(self) -> None:
        """One timepoint would teach one contrast regime, not the cohort's spread."""
        from spectro_nn.application.synth import generate_cases

        seen = [c.meta["timepoint"] for c in generate_cases(self._spec())]  # type: ignore[arg-type]

        assert seen == ["t24", "t48", "t72", "t168"]

    def test_the_corpus_lands_in_the_split_layout(self, tmp_path: Path) -> None:
        from spectro_nn.application.synth import generate_corpus

        written = generate_corpus(tmp_path, "probe", self._spec())  # type: ignore[arg-type]

        assert sorted(written) == ["test", "train", "val"]
        assert sum(len(paths) for paths in written.values()) == 4
        for split, paths in written.items():
            for path in paths:
                assert path.parent == tmp_path / "probe" / split

    def test_an_archive_carries_every_key_a_training_run_reads(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.application.synth import generate_corpus

        written = generate_corpus(tmp_path, "probe", self._spec())  # type: ignore[arg-type]
        archive = np.load(written["train"][0])

        for key in (
            "recon_act_conc",
            "rho_map",
            "smi_map",
            "segmentation",
            "segmentation_body",
            "lesion_maps",
        ):
            assert key in archive.files

    def test_the_target_is_the_activity_that_went_in(self, tmp_path: Path) -> None:
        """The pairing is the whole point: blurred input, unblurred target."""
        from spectro_nn.application.synth import generate_cases

        case = next(iter(generate_cases(self._spec())))  # type: ignore[arg-type]

        # The blur conserves activity but spreads it, so the target's peak must
        # exceed the reconstruction's — that IS the partial-volume effect.
        assert case.target.max() > case.recon.max()

    def test_the_manifest_records_the_generator_settings(self, tmp_path: Path) -> None:
        from spectro_nn.application.synth import generate_corpus
        from spectro_nn.io.synthetic_dataset import read_manifest

        generate_corpus(tmp_path, "probe", self._spec())  # type: ignore[arg-type]
        manifest = read_manifest(tmp_path / "probe")

        assert manifest["generator"]["noise_free"] is True
        assert manifest["generator"]["forward"]["fwhm_mm"] == 10.0
