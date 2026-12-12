# Serving InstaNovo Models

Koina serves [InstaNovo](https://github.com/instadeepai/InstaNovo) 1.3.0, for _de novo_ peptide sequencing, as
three Triton Python backend endpoints:

| Model | Description |
|---|---|
| `InstaNovo` | The InstaNovo transformer, decoding with beam search. |
| `InstaNovoPlus` | The InstaNovo+ diffusion model on its own. |
| `InstaNovoWithRefinement` | InstaNovo, then InstaNovo+ refining its predictions. Recommended for most workflows. |

The endpoints use the public [`instanovo`](https://pypi.org/project/instanovo/) package and the checkpoints of
its `v1.3.0` inference config: `instanovo-v1.3.0` and `instanovoplus-v1.3.0-alpha`. Their predictions are the
ones `instanovo predict` makes with that config: 5 beams, a 20 ppm precursor tolerance, isotope errors 0 to 2, and
the `low_recall` residue suppression. `InstaNovoWithRefinement` follows `instanovo predict --with-refinement`:
it keeps the transformer's prediction where the refinement no longer fits the precursor, and reports the
transformer's log probability of the sequence it returns.

The model code is in `models/InstaNovo/_common`: `instanovo_koina.py` makes the predictions and
`koina_triton.py` connects it to Triton.

## Requirements

InstaNovo 1.3.0 needs Python 3.11 or later, so it has its own image, built on
`nvcr.io/nvidia/tritonserver:24.12-py3` (Python 3.12, CUDA 12.6) with PyTorch 2.14 for CUDA 12.6. The image
holds the two checkpoints, checked against their SHA-256 sums, so starting it downloads nothing. Blackwell GPUs
need the CUDA 13.0 build, see [Build the Image](#build-the-image).

- A Linux host with an NVIDIA GPU, with a driver for CUDA 12.6 (R560 or later; data center GPUs also run on
  R470, R525, R535 and R545).
- Docker with BuildKit and the NVIDIA Container Toolkit, verified with:

```bash
docker run --rm --gpus all ubuntu:latest nvidia-smi
```

The model configs declare `KIND_GPU`, so Triton doesn't load the models without a GPU.

The main Koina image (targets `serving-develop` and `serving-prod`) doesn't have `instanovo`, so its
`start.py` skips the InstaNovo models: each lists `instanovo` in its `.requires` file.

## Build the Image

From the Koina repository root:

```bash
DOCKER_BUILDKIT=1 docker build \
  --target serving-instanovo-develop \
  -t koina-instanovo:1.3.0 \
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
  -t koina-instanovo:1.3.0-cu130 \
  .
```

The default, `cu126`, runs on drivers from 525 and GPUs up to Hopper. InstaNovo 1.3.0 needs PyTorch 2.13 or 2.14,
which PyTorch builds for these two CUDA versions only.

The build arguments `INSTANOVO_VERSION` (default `1.3.0`) and `TORCH_VERSION` (default `2.14.1`) choose other
releases, but the prefetched checkpoints and their checksums are those of 1.3.0.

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
  koina-instanovo:1.3.0
```

Set `MODEL_PATTERN='InstaNovo*'`: the InstaNovo image doesn't have the dependencies of the other Koina models.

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

Follow the startup logs, where all three models should reach `READY`:

```bash
docker logs -f koina-instanovo
```

## Runtime Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATTERN` | all models | `InstaNovo*` loads the three InstaNovo models. |
| `INSTANOVO_DEVICE` | `auto` | `cuda`, `cpu`, or `auto`, which uses CUDA when it is available. |
| `INSTANOVO_MODEL_ID` | `instanovo-v1.3.0` | Transformer model id from InstaNovo's `models.json`, or a checkpoint path. |
| `INSTANOVOPLUS_MODEL_ID` | `instanovoplus-v1.3.0-alpha` | InstaNovo+ model id, or a checkpoint path. |

Every other setting is the `v1.3.0` inference config of the installed `instanovo`. The number of beams is the
size of the `beam_*` outputs in each model's `config.pbtxt`. A model id other than the defaults is downloaded when
the model loads.

## Tensor Contract

All three endpoints take the same inputs:

| Input | Type | Shape | Description |
|---|---|---|---|
| `mz_array` | `FP32` | `[batch, peaks]` | m/z of each peak, padded. |
| `intensity_array` | `FP32` | `[batch, peaks]` | Intensity of each peak, padded. |
| `precursor_mz` | `FP32` | `[batch, 1]` | Precursor m/z. |
| `precursor_charge` | `INT32` | `[batch, 1]` | Precursor charge. |
| `num_peaks` | `INT32` | `[batch, 1]` | Number of peaks before padding. |

And return:

| Output | Type | Shape | Description |
|---|---|---|---|
| `predictions` | `BYTES` | `[batch, 1]` | The best prediction, as ProForma, e.g. `[UNIMOD:737]-MPSLPSYK[UNIMOD:737]`. |
| `predictions_tokenised` | `BYTES` | `[batch, 1]` | Its tokens, comma separated. |
| `token_log_probs` | `BYTES` | `[batch, 1]` | JSON list of its token log probabilities (empty for InstaNovo+, which scores whole sequences). |
| `log_probs` | `FP32` | `[batch, 1]` | Its log probability. |
| `confidence` | `FP32` | `[batch, 1]` | `exp(log_probs)`. |
| `delta_mass_ppm` | `FP32` | `[batch, 1]` | Its precursor mass error in ppm, at the closest isotope. |
| `beam_*` | as above | `[batch, 5]` | The same for each beam, best first. |

`InstaNovoWithRefinement` also returns the transformer's prediction before refinement:

| Output | Type | Shape | Description |
|---|---|---|---|
| `instanovo_predictions` | `BYTES` | `[batch, 1]` | The transformer's prediction. |
| `instanovo_log_probs` | `FP32` | `[batch, 1]` | Its log probability. |
| `instanovo_confidence` | `FP32` | `[batch, 1]` | Its confidence. |

A spectrum without peaks or precursor m/z, or with a charge outside 1 to 10, gets no prediction: an empty
string, log probability `-inf`, confidence 0 and `delta_mass_ppm` NaN. So does a spectrum for which the decoder
finds no peptide.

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
    --model InstaNovoWithRefinement \
    --server localhost:8500 \
    --concurrency 2 \
    --output predictions.csv
```

| Option | Description |
|---|---|
| `--model` | `InstaNovo`, `InstaNovoPlus`, or `InstaNovoWithRefinement`. |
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

`clients/python/test/InstaNovo/test_instanovo.py` checks that the three endpoints predict the annotated peptides
of four spectra from InstaNovo's `sample_data/v1.3.0_modifications.mgf`. The tests are skipped on a server that
doesn't serve InstaNovo.

## Troubleshooting

### `KIND_GPU but no GPUs are available`

Docker can't see the GPU. Check:

```bash
nvidia-smi
docker run --rm --gpus all ubuntu:latest nvidia-smi
```

Then restart the container with `--gpus all`, or with the right `--gpus device=...`.

### Other Koina models fail to load in the InstaNovo image

Set `MODEL_PATTERN='InstaNovo*'`. The InstaNovo image has only the dependencies of InstaNovo.
