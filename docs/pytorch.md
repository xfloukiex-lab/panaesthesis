# Inspect and change a PyTorch model

Run these commands from the repository root with a compatible CPU build of PyTorch.

```sh
python -m pip install -e ".[torch]"
python examples/inspect_and_intervene.py
```

The [example](../examples/inspect_and_intervene.py) uses a two-input linear
layer. Its second weight is 3 and its second input feature is 2 in the first
example. Removing that contribution changes the output from 8 to 2. The
conditional block leaves the second example at 5. The script checks both the
restored weight and the original output.

## Address a computation

```python
from hodos_monitor.access import Site, instruments, parameter

scope, knife, guard = instruments(model.eval())
layout = scope.inventory()
weight = parameter("0.weight", (0, 1))
feature = Site("0", (slice(None), 1), "in.0")
value = scope.read(weight)
```

Use the module names in `layout["modules"]` for your own model. An existing
`TorchModuleAdapter` also exposes `adapter.instruments()`. Close the adapter
when finished to release its hooks.

| Operation | What it returns or changes |
| --- | --- |
| `scope.inventory()` | Named modules, parameters, buffers, shapes, dtypes and alias metadata |
| `scope.read(weight)` | An independent CPU copy of the selected tensor or slice |
| `scope.observe({"x": feature})` | A context with a list of captured values per label, one entry per call |
| `knife.cut(feature)` | A temporary zero at the selected live signal |
| `knife.replace(weight, value)` | A temporary weight change, including any tied uses |
| `guard.block_where(feature, predicate)` | A temporary block where the predicate returns a same-shaped Boolean mask |

Signal paths include `in.0` for the first positional input, `out` for a tensor
output, and `out.0` for the first element of a plain tuple or list. Use a narrow
slice for large activations. Capture costs grow with the number of calls.
Operation tracing can observe eager tensor operations. Unexecuted paths,
opaque state and private arithmetic inside fused kernels remain hidden.

Use one owner per model during intervention. Hooks and temporary weight writes
affect other calls on the same object. Removing them does not rewind a generation.
For a controlled comparison, replay identical tokens and positions or restore
the cache, recurrent state and sampling state before each branch. The supplied
cache helpers target specific CPU layouts.

## Evaluate a candidate

- `attach.attach` and `attach.attach_rows` apply low-rank factors at runtime.
  Saving the underlying model alone leaves these hook-based changes out.
- `discovery` and `subspace_transfer` support restricted dense paths. Check
  protected outputs and use an independent task evaluation before inferring
  that a capability transferred.
- `integrity` can reconstruct some low-rank changes from a trusted prior
  record. Verify the provenance of that record separately.
- `adjudicate` evaluates proposed class changes over an explicit set of
  inputs. The caller supplies trusted examples, a mapping of equivalent
  classes and the output columns to protect. `verified_state` returns a
  candidate state or a refusal with a decision record. Incorrect equivalence
  assumptions can invalidate the result. Approval is limited to the checked
  inputs and outputs.

These research helpers have different architecture and evidence requirements.
A changed score alone cannot establish a repair. Compare with an unchanged
model and a simpler control, count lost successes, and check a separately
saved copy after reload. Preserve the original checkpoint.

## Local checkpoints and tests

Install `.[hf]` for local Transformers and safetensors access. The disk reader
can inspect one tensor slice without constructing the whole model.

```sh
python -m hodos_monitor.inspect_model /path/to/checkpoint --source disk --name model.embed_tokens.weight --index 0,0:8
```

Use an actual tensor name from the checkpoint. To run the CPU regression suite
from a source checkout, install the test dependencies and use unittest.

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```
