# Serving InstaNovo Models

Koina serves [InstaNovo](https://github.com/instadeepai/InstaNovo), for _de novo_ peptide sequencing, as six
Triton Python backend endpoints. Each predicts as an `instanovo` command does:

| Model | Predicts as | Description |
|---|---|---|
| `InstaNovo` | `instanovo predict` | The InstaNovo transformer, decoding with beam search. |
| `InstaNovoWithRefinement` | `instanovo predict --with-refinement` | InstaNovo, then InstaNovo+ refining its predictions. |
| `InstaNovoEnsemble` | `instanovo predict -i instanovo-v1.3.0-seed101 -i instanovo-v1.3.0-seed102 -i instanovo-v1.3.0-seed103` | The three v1.3.0 seeds voting per spectrum, the most accurate way to predict with v1.3.0. |
| `InstaNovoEnsembleWithRefinement` | the same with `--with-refinement` | The ensemble, then InstaNovo+ refining its predictions. |
| `InstaNovoPlus` | `instanovo diffusion predict` | The InstaNovo+ diffusion model on its own: _de novo_, or refining predictions sent with the spectra. |
| `InstaNovoEncoder` | `instanovo predict save_encoder_outputs=true` | The transformer's encoder output of each spectrum, a vector to compare or cluster spectra with. |

The predictions are made by `instanovo.serving.koina` in the [`instanovo`](https://pypi.org/project/instanovo/)
package (1.4.0 or later), with the predictors, inference config (`v1.3.0`) and checkpoints of the command line:
5 beams, a 20 ppm precursor tolerance, isotope errors 0 to 2, the `low_recall` residue suppression, and with
refinement, the rules that decide when InstaNovo+'s refinement replaces the transformer's prediction. InstaNovo's
tests check that each endpoint predicts what its command predicts. `models/InstaNovo/_common/koina_triton.py`
connects it to Triton, and the model directory names the endpoint.

## Requirements

InstaNovo needs Python 3.11 or later, so it has its own image, built on `nvcr.io/nvidia/tritonserver:24.12-py3`
(Python 3.12, CUDA 12.6) with PyTorch 2.14 for CUDA 12.6. The image holds the four v1.3.0 checkpoints, checked
against their SHA-256 sums, so starting it downloads nothing. Blackwell GPUs need the CUDA 13.0 build, see
[Build the Image](#build-the-image).

- A Linux host with an NVIDIA GPU, with a driver for CUDA 12.6 (R560 or later; data center GPUs also run on
  R470, R525, R535 and R545).
- Docker with BuildKit and the NVIDIA Container Toolkit, verified with:

```bash
docker run --rm --gpus all ubuntu:latest nvidia-smi
```

The model configs declare `KIND_GPU`, so Triton doesn't load the models without a GPU. Each endpoint loads its own
copy of its checkpoints: the ensembles three transformers, the refining endpoints InstaNovo+ as well. On a GPU with
little memory, load only the endpoints you use, with `MODEL_PATTERN`.

The main Koina image (targets `serving-develop` and `serving-prod`) doesn't have `instanovo`, so its `start.py`
skips the InstaNovo models: each lists `instanovo.serving.koina` in its `.requires` file.

## Build the Image

From the Koina repository root:

```bash
DOCKER_BUILDKIT=1 docker build \
  --target serving-instanovo-develop \
  -t koina-instanovo \
  .
```

`serving-instanovo-develop` takes the models from a volume, as `serving-develop` does.
`serving-instanovo-prod` copies them into the image, as `serving-prod` does.

For Blackwell GPUs, such as the RTX 50 series or B200, build PyTorch for CUDA 13.0 instead, which needs NVIDIA
driver 580 or later:

```bash
DOCKER_BUILDKIT=1 docker build \
  --target serving-instanovo-develop \
  --build-arg TORCH_CUDA=cu130 \
  -t koina-instanovo:cu130 \
  .
```

The default, `cu126`, runs on drivers from 525 and GPUs up to Hopper. InstaNovo needs PyTorch 2.13 or 2.14, which
PyTorch builds for these two CUDA versions only.

The build argument `INSTANOVO` is what pip installs as InstaNovo, by default `instanovo==1.4.0`. To build with an
InstaNovo that isn't on PyPI, such as a branch, give its wheel in the `instanovo-wheels` build context:

```bash
(cd ../InstaNovo && uv build --wheel -o /tmp/instanovo-wheels)
DOCKER_BUILDKIT=1 docker build \
  --target serving-instanovo-develop \
  --build-context instanovo-wheels=/tmp/instanovo-wheels \
  --build-arg INSTANOVO=/instanovo-wheels/instanovo-1.4.0-py3-none-any.whl \
  -t koina-instanovo:dev \
  .
```

## Start a Local Triton Server

```bash
docker run -d --rm \
  --name koina-instanovo \
  --gpus all \
  --shm-size 8G \
  -e MODEL_PATTERN='InstaNovo*' \
  -p 8500:8500 \
  -p 8501:8501 \
  -p 8502:8502 \
  -v "$PWD/models:/models" \
  koina-instanovo
```

Set `MODEL_PATTERN`: the InstaNovo image doesn't have the dependencies of the other Koina models. `InstaNovo*`
loads all six endpoints, `InstaNovoEnsemble*` the two ensembles, `InstaNovo` the transformer alone.

| Port | Service |
|---|---|
| `8500` | Triton gRPC inference API |
| `8501` | Triton HTTP inference API |
| `8502` | Triton metrics |

Wait until Triton is ready. The endpoint answers with an empty body:

```bash
curl -fsS http://localhost:8501/v2/health/ready && echo ready
```

Inspect a model:

```bash
curl -sS http://localhost:8501/v2/models/InstaNovoWithRefinement | python3 -m json.tool
```

Follow the startup logs, where the models should reach `READY`:

```bash
docker logs -f koina-instanovo
```

## Runtime Configuration

Every setting of InstaNovo's inference config can be changed with a Hydra override, as on the command line:

| Where | Applies to | Example |
|---|---|---|
| `INSTANOVO_OVERRIDES` environment variable | every endpoint | `-e INSTANOVO_OVERRIDES='use_knapsack=true suppressed_residues=[]'` |
| `instanovo_overrides` parameter of a model's `config.pbtxt` | that endpoint | `parameters { key: "instanovo_overrides" value: { string_value: "refine_all=true" } }` |

Overrides are split as a shell splits words, and a later one wins: the endpoint's own settings, then the
`config.pbtxt` parameter, then the environment variable. Among them:

| Override | Description |
|---|---|
| `instanovo_model=<id or path>` | Another transformer checkpoint, by its id in InstaNovo's `models.json` or a path. |
| `instanovo_plus_model=<id or path>` | Another InstaNovo+ checkpoint. |
| `ensemble_models=[<id>,<id>]` | The checkpoints that vote with `instanovo_model` in the ensemble endpoints. |
| `use_knapsack=true` | Knapsack beam search, as `instanovo predict use_knapsack=true`. |
| `suppression=<name>`, `suppressed_residues=[...]` | The residues the decoders never predict. |
| `residue_remapping=<name>` | How residue spellings map onto the model's residues. |

The number of beams is the size of the `beam_*` outputs in each model's `config.pbtxt`. A model instance of kind
`KIND_CPU` predicts on the CPU. Checkpoints are read from `INSTANOVO_CACHE_DIR`, `/opt/instanovo/checkpoints` in
the image, and one not there, such as another model id, is downloaded to it when the model loads.

## Tensor Contract

Every endpoint takes these inputs:

| Input | Type | Shape | Description |
|---|---|---|---|
| `mz_array` | `FP32` | `[batch, peaks]` | m/z of each peak, padded. |
| `intensity_array` | `FP32` | `[batch, peaks]` | Intensity of each peak, padded. |
| `precursor_mz` | `FP32` | `[batch, 1]` | Precursor m/z. |
| `precursor_charge` | `INT32` | `[batch, 1]` | Precursor charge. |
| `num_peaks` | `INT32` | `[batch, 1]` | Number of peaks before padding. |

`InstaNovoPlus` also takes two optional inputs. With them it refines the predictions they hold, as
`instanovo diffusion predict` refines the predictions of a `refinement_path` CSV. Without them it predicts
_de novo_:

| Input | Type | Shape | Description |
|---|---|---|---|
| `peptide_sequences` | `BYTES` | `[batch, 1]` | A prediction of each spectrum, as ProForma or InstaNovo tokens. Empty for none. |
| `peptide_log_probs` | `FP32` | `[batch, 1]` | Its log probability, 0 when not sent. A prediction can be kept over its refinement only below log(0.9). |

The endpoints that predict peptides return:

| Output | Type | Shape | Description |
|---|---|---|---|
| `predictions` | `BYTES` | `[batch, 1]` | The prediction, as ProForma, e.g. `[UNIMOD:737]-MPSLPSYK[UNIMOD:737]`. |
| `predictions_tokenised` | `BYTES` | `[batch, 1]` | Its tokens, comma separated. |
| `token_log_probs` | `BYTES` | `[batch, 1]` | JSON list of its token log probabilities (empty for InstaNovo+, which scores whole sequences). |
| `log_probs` | `FP32` | `[batch, 1]` | Its log probability. With refinement, the transformer's log probability of the sequence returned. |
| `confidence` | `FP32` | `[batch, 1]` | `exp(log_probs)`. |
| `delta_mass_ppm` | `FP32` | `[batch, 1]` | Its precursor mass error in ppm, at the closest isotope. |
| `beam_*` | as above | `[batch, 5]` | The same for each of the transformer's beams, best first. Not for `InstaNovoPlus`. |

The ensembles also return:

| Output | Type | Shape | Description |
|---|---|---|---|
| `ensemble_agreement` | `INT32` | `[batch, 1]` | How many of the three checkpoints gave the transformer's prediction. |

The refining endpoints also return:

| Output | Type | Shape | Description |
|---|---|---|---|
| `instanovo_predictions` | `BYTES` | `[batch, 1]` | The transformer's prediction, before refinement. |
| `instanovo_log_probs` | `FP32` | `[batch, 1]` | Its log probability. |
| `instanovo_confidence` | `FP32` | `[batch, 1]` | Its confidence. |
| `instanovoplus_predictions` | `BYTES` | `[batch, 1]` | InstaNovo+'s refinement, which `predictions` holds unless the transformer's prediction was kept. |
| `instanovoplus_log_probs` | `FP32` | `[batch, 1]` | InstaNovo+'s log probability of it. |

`InstaNovoEncoder` returns:

| Output | Type | Shape | Description |
|---|---|---|---|
| `encoder_output` | `FP32` | `[batch, features]` | The transformer's encoder output, averaged over the spectrum's peaks. |

A spectrum without peaks or precursor m/z, or with a charge outside 1 to 10, gets no prediction: an empty
string, log probability `-inf`, confidence 0 and `delta_mass_ppm` NaN, and an `encoder_output` of NaN. So does a
spectrum for which the decoder finds no peptide.

InstaNovo+ samples its predictions. Each request is seeded the same way, so a request sent again gets the same
predictions.

## HTTP Inference Example

One spectrum, from InstaNovo's `sample_data/spectra.mgf`, with its five most intense peaks:

```bash
curl -sS -X POST http://localhost:8501/v2/models/InstaNovo/infer \
  -H 'Content-Type: application/json' \
  -d '{
    "inputs": [
      {"name": "mz_array", "shape": [1, 5], "datatype": "FP32", "data": [110.0711, 175.1185, 272.1714, 400.2299, 563.2930]},
      {"name": "intensity_array", "shape": [1, 5], "datatype": "FP32", "data": [0.30, 0.19, 0.25, 0.40, 0.35]},
      {"name": "precursor_mz", "shape": [1, 1], "datatype": "FP32", "data": [451.25348]},
      {"name": "precursor_charge", "shape": [1, 1], "datatype": "INT32", "data": [2]},
      {"name": "num_peaks", "shape": [1, 1], "datatype": "INT32", "data": [5]}
    ],
    "outputs": [
      {"name": "predictions", "parameters": {"binary_data": false}},
      {"name": "confidence", "parameters": {"binary_data": false}}
    ]
  }' | python3 -m json.tool
```

With so few peaks the prediction is a guess. Send whole spectra for real predictions.

## End-to-end MGF Prediction

`clients/python/examples/instanovo_mgf.py` reads an MGF file, pads batches of spectra, sends them to Triton over
gRPC, and writes the predictions to a CSV file:

```bash
uv run \
  --with "tritonclient[grpc]" \
  --with pyteomics \
  --with pandas \
  --with numpy \
  python clients/python/examples/instanovo_mgf.py input.mgf \
    --model InstaNovoEnsembleWithRefinement \
    --server localhost:8500 \
    --concurrency 2 \
    --output predictions.csv
```

| Option | Description |
|---|---|
| `--model` | `InstaNovo`, `InstaNovoWithRefinement` (default), `InstaNovoEnsemble`, `InstaNovoEnsembleWithRefinement` or `InstaNovoPlus`. |
| `--server` | Triton gRPC endpoint, e.g. `localhost:8500`. |
| `--batch-size` | Spectra per request, 16 by default. |
| `--concurrency` | Requests in flight, 1 by default. 2 or more sends them asynchronously. |
| `--timeout` | Client-side timeout per request, in seconds. |
| `--ssl` | Connect with TLS. |
| `--output` | The CSV file to write. |

The CSV has, for each spectrum, its index, title and precursor, then every output of the model, with one column
per beam for the `beam_*` outputs.

For large files, `--concurrency 2` keeps the GPU busy while the client prepares the next batch. Higher values
mostly add queueing and memory use on a single GPU.

## Tests

`clients/python/test/InstaNovo/test_instanovo.py` checks that the endpoints predict the annotated peptides of four
spectra from InstaNovo's `sample_data/v1.3.0_modifications.mgf`, that `InstaNovoPlus` refines given predictions,
and the shapes of every output. The tests are skipped on a server that doesn't serve InstaNovo.

## Troubleshooting

### `KIND_GPU but no GPUs are available`

Docker can't see the GPU. Check:

```bash
nvidia-smi
docker run --rm --gpus all ubuntu:latest nvidia-smi
```

Then restart the container with `--gpus all`, or with the right `--gpus device=...`.

### `CUDA error: no kernel image is available for execution on the device`

The GPU is newer than the PyTorch build: build the image with `--build-arg TORCH_CUDA=cu130`.

### `CUDA out of memory` while the models load

Load fewer endpoints with `MODEL_PATTERN`, such as `InstaNovoEnsembleWithRefinement`.

### Other Koina models fail to load in the InstaNovo image

Set `MODEL_PATTERN='InstaNovo*'`. The InstaNovo image has only the dependencies of InstaNovo.
