"""Tests of the InstaNovo endpoints.

They run on the InstaNovo image (Dockerfile target serving-instanovo-develop) and are skipped on a server
that doesn't serve InstaNovo, such as the main Koina image.

The spectra are four of InstaNovo 1.3.0's sample_data/v1.3.0_modifications.mgf, from public PRIDE datasets.
The endpoints predict as the `instanovo` commands do, which InstaNovo's own tests check
(tests/unit_test/serving_test/koina_test.py), so these check what Koina adds: the tensors.
"""

from pathlib import Path

import numpy as np
import pytest
import requests
import tritonclient.grpc as grpcclient

from test.server_config import SERVER_GRPC, SERVER_HTTP

# The endpoints that predict peptides, and whether they refine with InstaNovo+ and vote as an ensemble.
PREDICTORS = {
    "InstaNovo": (False, False),
    "InstaNovoWithRefinement": (True, False),
    "InstaNovoEnsemble": (False, True),
    "InstaNovoEnsembleWithRefinement": (True, True),
    "InstaNovoPlus": (False, False),
}
MODEL_NAMES = (*PREDICTORS, "InstaNovoEncoder")
DATA = Path(__file__).parent
# The annotated peptides of the test spectra. InstaNovo 1.3.0 predicts each of them.
EXPECTED = [
    "[UNIMOD:737]-MPSLPSYK[UNIMOD:737]",
    "[UNIMOD:2016]-YFDPANGK[UNIMOD:2016]",
    "GPPR[UNIMOD:36]GGPGGELPR",
    "K[UNIMOD:747]FGVLSDNFK",
]
BEAMS = 5


def _served(model_name: str) -> bool:
    try:
        return (
            requests.get(
                f"{SERVER_HTTP}/v2/models/{model_name}/ready", timeout=1
            ).status_code
            == 200
        )
    except requests.RequestException:
        return False


pytestmark = pytest.mark.skipif(
    not _served("InstaNovo"), reason="This server doesn't serve InstaNovo."
)


def _arrays() -> dict[str, np.ndarray]:
    return {
        name: np.load(DATA / f"arr_InstaNovo_{name}.npy")
        for name in ("mz", "intensity", "precursor_mz", "precursor_charge", "num_peaks")
    }


def _inputs(arrays: dict[str, np.ndarray]) -> list[grpcclient.InferInput]:
    tensors = []
    for name, key, dtype in (
        ("mz_array", "mz", "FP32"),
        ("intensity_array", "intensity", "FP32"),
        ("precursor_mz", "precursor_mz", "FP32"),
        ("precursor_charge", "precursor_charge", "INT32"),
        ("num_peaks", "num_peaks", "INT32"),
    ):
        tensor = grpcclient.InferInput(name, arrays[key].shape, dtype)
        tensor.set_data_from_numpy(arrays[key])
        tensors.append(tensor)
    return tensors


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") for value in values.reshape(-1)]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_available_http(model_name: str) -> None:
    req = requests.get(f"{SERVER_HTTP}/v2/models/{model_name}", timeout=1)
    assert req.status_code == 200


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_available_grpc(model_name: str) -> None:
    triton_client = grpcclient.InferenceServerClient(url=SERVER_GRPC)
    assert triton_client.is_model_ready(model_name)


@pytest.mark.parametrize("model_name", PREDICTORS)
def test_inference(model_name: str) -> None:
    triton_client = grpcclient.InferenceServerClient(url=SERVER_GRPC)
    result = triton_client.infer(model_name, inputs=_inputs(_arrays()))
    size = len(EXPECTED)
    refines, ensemble = PREDICTORS[model_name]

    for name in (
        "predictions",
        "predictions_tokenised",
        "token_log_probs",
        "log_probs",
        "confidence",
        "delta_mass_ppm",
    ):
        assert result.as_numpy(name).shape == (size, 1), name
    assert _decode(result.as_numpy("predictions")) == EXPECTED
    confidence = result.as_numpy("confidence").reshape(-1)
    assert np.all((confidence > 0.5) & (confidence <= 1))
    assert np.all(np.abs(result.as_numpy("delta_mass_ppm")) < 20)

    if refines:
        assert _decode(result.as_numpy("instanovo_predictions")) == EXPECTED
        assert _decode(result.as_numpy("instanovoplus_predictions")) == EXPECTED
        for name in (
            "instanovo_log_probs",
            "instanovo_confidence",
            "instanovoplus_log_probs",
        ):
            assert result.as_numpy(name).shape == (size, 1), name
    if ensemble:
        agreement = result.as_numpy("ensemble_agreement")
        assert agreement.shape == (size, 1)
        assert np.all((agreement >= 1) & (agreement <= 3))
    if model_name == "InstaNovoPlus":
        # InstaNovo+ returns its best prediction only.
        return
    for name in (
        "beam_predictions",
        "beam_predictions_tokenised",
        "beam_token_log_probs",
        "beam_log_probs",
        "beam_confidence",
        "beam_delta_mass_ppm",
    ):
        assert result.as_numpy(name).shape == (size, BEAMS), name
    assert _decode(result.as_numpy("beam_predictions")[:, :1]) == EXPECTED


def test_instanovoplus_refines_given_predictions() -> None:
    """InstaNovoPlus refines the predictions sent with the spectra, as `instanovo diffusion predict` refines a CSV."""
    sequences = np.array([[peptide.encode()] for peptide in EXPECTED], dtype=object)
    peptide_sequences = grpcclient.InferInput(
        "peptide_sequences", sequences.shape, "BYTES"
    )
    peptide_sequences.set_data_from_numpy(sequences)
    log_probs = np.zeros((len(EXPECTED), 1), dtype=np.float32)
    peptide_log_probs = grpcclient.InferInput(
        "peptide_log_probs", log_probs.shape, "FP32"
    )
    peptide_log_probs.set_data_from_numpy(log_probs)
    triton_client = grpcclient.InferenceServerClient(url=SERVER_GRPC)
    result = triton_client.infer(
        "InstaNovoPlus",
        inputs=[*_inputs(_arrays()), peptide_sequences, peptide_log_probs],
    )
    assert _decode(result.as_numpy("predictions")) == EXPECTED


def test_encoder_output() -> None:
    """InstaNovoEncoder returns one vector per spectrum, NaN for one it can't encode."""
    arrays = _arrays()
    arrays["precursor_charge"][1, 0] = 0
    triton_client = grpcclient.InferenceServerClient(url=SERVER_GRPC)
    result = triton_client.infer("InstaNovoEncoder", inputs=_inputs(arrays))
    encoder_output = result.as_numpy("encoder_output")
    assert encoder_output.shape[0] == len(EXPECTED)
    assert encoder_output.shape[1] > 0
    assert np.all(np.isfinite(encoder_output[[0, 2, 3]]))
    assert np.all(np.isnan(encoder_output[1]))


def test_invalid_spectra() -> None:
    """A spectrum without peaks, precursor m/z or a valid charge gets no prediction, the others are unaffected."""
    arrays = _arrays()
    arrays["num_peaks"][0, 0] = 0
    arrays["precursor_charge"][1, 0] = 0
    arrays["precursor_mz"][2, 0] = 0
    triton_client = grpcclient.InferenceServerClient(url=SERVER_GRPC)
    result = triton_client.infer("InstaNovo", inputs=_inputs(arrays))

    assert _decode(result.as_numpy("predictions")) == ["", "", ""] + EXPECTED[3:]
    assert np.all(np.isneginf(result.as_numpy("log_probs")[:3]))
    assert np.all(result.as_numpy("confidence")[:3] == 0)
    assert np.all(np.isnan(result.as_numpy("delta_mass_ppm")[:3]))
