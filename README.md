# Panaesthesis

**Panaesthesis** (Greek *pan-*, all + *aisthesis*, perception — “all-perception”)
helps you inspect a system, change one part and measure the effect. The desktop
app and CLI map relations between signals. The Python API also works directly
with PyTorch weights, activations and exposed state. Hodos measurements are
optional for these operations.

## Three instruments

- **Hodoscope** inspects model structure, tensor values and live signals.
  Use `portrait`, `live`, `field` and `family` to study relations.
- **Hodotome** cuts or replaces a signal and tests changes to selected weights.
  Scoped interventions restore the original state they modified on exit.
- **Hodophylax** blocks a signal when a condition holds. A per-element mask
  can block one example while passing another through unchanged.

See the [PyTorch guide](docs/pytorch.md) for a runnable example, installation
options, and the limits of the experimental repair and transfer tools.

## Optional Hodos measurements

- **Diastema** — how far apart two parts live, as distributions, over the run.
- **Symploke** — how much a relationship *creates* beyond its parts (surplus
  over the product of marginals, z-scored against a shuffle null).
- **Systasis** — the constitution of the parts (named, reported honestly when it
  does not clear).
- **Chronos** — lived time: how much time a process lived per step.

## Connect your own system

The app and CLI use model adapters. Supported inputs include the following.

- `npz:<path>` — a numpy checkpoint (Conv / Affine / MLP).
- `torch:<file.py>:<attr>` — any `torch.nn.Module` (needs `torch`).
- `data:<path>` — **bring your own data.** A table of observations × parts,
  where each part carries a short profile: an `.npz` with `values` (or `inputs`)
  of shape `(observations, parts, profile)` and optional `parts` names. Each
  part becomes a sensor; the instrument maps the relations among them and lets
  you reshape one. Nothing about any domain is assumed — spectra, channels,
  sensors, flows are all just parts.

## Install

With Python 3.9 or later, install from the repository root.

```
python -m pip install -e .
```

For PyTorch models use `python -m pip install -e ".[torch]"`. The desktop demo and NumPy workflows work without PyTorch.

## Quick start

Try the bundled font-free demo:

```
python -m hodos_monitor.app        # the desktop app: Connect -> Try the demo
```

Or from the command line, map every relation in a dataset you bring:

```
python -m hodos_monitor field --model data:your_data.npz --out ./out
```

where `your_data.npz` holds `inputs` of shape `(observations, parts, profile)`.
Coupled parts read closer than unrelated ones; the full matrix is written to
`field_metrics.json` and drawn to `field.png`.

Portrait a model instead:

```
python -m hodos_monitor portrait --model npz:model.npz --out ./portraits/v1
python -m hodos_monitor portrait --model torch:mymodel.py:net --stimulus array:inputs.npz --out ./portraits/mlp
```

`--taps early,late,output` overrides the default tap choice; `--n-pair N` sets
the Symploke pairing count.

## Reshape a relation

The monitor watches; the Hodotome acts. Name specific wires to couple or cut;
everything else runs bit-identical, so cause maps to effect:

```
python -m hodos_monitor splice --model npz:model.npz --splice 5:12 --cut 3:44 --out ./spliced/v1
python -m hodos_monitor intervene --model torch:mymodel.py:net --level head --op cut --out ./out
```

Each reshape is paired with a whole-field before/after map, so you see the
system reorganize, not just one number move.

## Guard a relation (Hodophylax)

The guard watches a trigger and acts only when it crosses a threshold. A
conditional gate suppresses a target's columns at the fired steps and only
there; the output guardrail masks forbidden token ids at a connected language
model's output so it cannot emit them:

```
python -m hodos_monitor intervene --model torch:mymodel.py:net --op gate --driver <tap> --gate-k 1.0 --out ./out
python -m hodos_monitor guardrail --generate --model hf:Qwen/Qwen2.5-0.5B --prompt "The little robot learned to" --block-text "count,1,2,3" --out ./out
```

The `hf:<model_id>` adapter and `guardrail --generate` need `torch` and
`transformers` (the `hf` extra). The gate on a `torch:` model needs only `torch`.

## Honesty labels (kept on every reading)

- **Compute, don't decorate** — every curve is the published math, not tuned.
- **Nulls as loudly as positives** — a relation that does not clear its null is
  reported as such.
- **Systasis is ghosted** — it did not clear; its box stays ghosted, a reminder,
  not a result.
- **Chronos τ is one sampling's reading** — never presented as universal.
- **Section caps are the input regimes we fed**, not regimes the equations
  derived. When the computed reading does not follow them, that mismatch *is* the
  finding.

## License

Apache-2.0. See `LICENSE`.

Built on the Hodos equations from the Vektorgeist research programme
(Alexander Parnell · Vektorgeist).
