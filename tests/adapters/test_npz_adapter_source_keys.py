"""Tests for the adapter's role → disk-key translation.

``_source_key_map`` is the single place that turns canonical pipeline keys
into on-disk NPZ member names. It is *total*: every key the adapter can
request (auxiliary roles, model input keys, passthrough keys) has an entry, so
``_load_volume`` is never asked to guess. ``.get(key, key)`` consumers are
unaffected because the added entries are identities.
"""

from __future__ import annotations

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter


def _adapter(**kw: object) -> NiftiAdapter:
    kwargs: dict[str, object] = {
        "model_input_keys": ("recon_act_conc", "rho_map"),
        "target_key": "smi_map",
        "seg_key": "segmentation",
        "body_mask_key": "segmentation_body",
    }
    kwargs.update(kw)
    return NiftiAdapter(**kwargs)  # type: ignore[arg-type]


def test_source_key_map_covers_every_requested_key() -> None:
    """Model input keys and passthrough keys get identity entries."""
    adapter = _adapter(passthrough_keys=("smi_map",))
    assert adapter._source_key_map() == {
        "recon_act_conc": "recon_act_conc",
        "rho_map": "rho_map",
        "smi_map": "smi_map",
        "target": "smi_map",
        "seg": "segmentation",
        "body_mask": "segmentation_body",
    }


def test_lesion_map_entry_only_when_configured() -> None:
    assert "lesion_map" not in _adapter()._source_key_map()
    assert _adapter(lesion_map_key="lesion_maps")._source_key_map()["lesion_map"] == (
        "lesion_maps"
    )


def test_canonical_input_key_is_not_a_role_entry() -> None:
    """``input`` is assembled by ``BuildModelInputd``; it is never loaded."""
    assert "input" not in _adapter()._source_key_map()


def test_role_entries_win_when_an_input_key_shadows_a_role_name() -> None:
    """A model input literally named ``target`` must not clobber the role entry."""
    adapter = _adapter(model_input_keys=("target", "rho_map"), target_key="smi_map")
    assert adapter._source_key_map()["target"] == "smi_map"


def test_required_file_keys_dedup_inputs_against_roles() -> None:
    adapter = _adapter(model_input_keys=("recon_act_conc", "seg"))
    assert adapter._required_file_keys() == (
        "recon_act_conc",
        "seg",
        "target",
        "body_mask",
    )


def test_required_file_keys_append_lesion_map_when_configured() -> None:
    adapter = _adapter(lesion_map_key="lesion_maps")
    assert adapter._required_file_keys()[-1] == "lesion_map"


def test_required_source_keys_translate_roles_and_keep_inputs() -> None:
    adapter = _adapter(lesion_map_key="lesion_maps")
    assert adapter._required_source_keys() == (
        "recon_act_conc",
        "rho_map",
        "smi_map",
        "segmentation",
        "segmentation_body",
        "lesion_maps",
    )


def test_passthrough_keys_are_eval_only_and_untranslated() -> None:
    adapter = _adapter(passthrough_keys=("extra_volume",))
    assert "extra_volume" not in adapter._required_file_keys()
    assert adapter._eval_required_file_keys()[-1] == "extra_volume"
    assert adapter._eval_required_source_keys()[-1] == "extra_volume"


def test_passthrough_key_equal_to_the_target_disk_key_is_deduplicated() -> None:
    """``passthrough_keys: [smi_map]`` with ``target_key: smi_map`` (shipped
    presets) loads the archive member once for two pipeline keys."""
    adapter = _adapter(passthrough_keys=("smi_map",))
    assert adapter._eval_required_file_keys().count("smi_map") == 1
    assert adapter._eval_required_source_keys().count("smi_map") == 1
