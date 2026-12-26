# 0007 — Address volumes by role through a versioned dataset schema

> **Status:** Accepted · **Date:** 2026-08 (implemented by 2026-09-17)

## Context

Three namespaces named the same volumes: pipeline keys (`input`, `target`, …),
NPZ array names (`recon_act_conc`, `smi_map`, …) and derived keys. At least six
separate alias tables translated between them. Two silent wrong-number bugs
followed. Global percentile statistics could read an arbitrary archive member
for model inputs, and a cached normalization artifact could not tell two
target volumes apart. A missing array surfaced as a `KeyError` mid-epoch, long
after the run had started.

## Decision

- `core/volume_roles.py` fixes the role vocabulary: `input`, `target`, `seg`,
  `body_mask`, `lesion_map` (plus `passthrough`). It is torch-free.
- `data.volumes` (`DatasetSchema`) maps each role to the NPZ key(s) that fill
  it, per dataset. The flat `data.*_key` fields are deprecated but still
  mirrored, so every persisted `config.json` and catalog row keeps loading.
- `application/data_precheck.py` validates the dataset against the schema
  before any run artifact or tracking run exists (`data.check`). The same
  check is `spectro check-data`.

## Consequences

- One place says which array is which. The two silent bugs were closed with
  it, and missing or inconsistent data fails at start-up.
- Cost: the mirrored legacy fields must stay until old configs no longer
  matter. The CT clamp window must be given in the unit the key is stored in
  (`rho_map` is g/mL, not HU), which the check reports.

## Evidence

- Delivery plan: [plans/2026-08-volume-roles.md](../plans/2026-08-volume-roles.md) (historical).
- `42290ef` (`spectro check-data`), `src/spectro_nn/core/volume_roles.py`,
  `src/spectro_nn/application/data_precheck.py`.
- [check-data](../cli/check-data.md), [Methods §2](../methods.md#2-data-on-disk).
