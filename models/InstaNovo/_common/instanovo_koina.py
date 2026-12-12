"""Koina serving adapter for InstaNovo 1.3.0.

Wraps the public `instanovo` package (https://pypi.org/project/instanovo/) for the Triton Python backend:
padded numpy batches in, one row of predictions per spectrum out. It has no Triton dependency, so it can
be tested on its own.

Predictions follow `instanovo predict` with the package's `v1.3.0` inference config: its checkpoints,
beam search settings, residue suppression and, for `InstaNovoWithRefinement`, the rules that decide when
InstaNovo+'s refinement replaces the transformer's prediction (see `CombinedPredictor` in
`instanovo.diffusion.predict`).
"""

from __future__ import annotations

import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import numpy as np
import torch
from numpy.typing import NDArray

from instanovo.constants import (
    DEFAULT_INFERENCE_CONFIG_NAME,
    DEFAULT_INFERENCE_CONFIG_PATH,
)
from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.inference import BeamSearchDecoder, Decoder, GreedyDecoder
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.types import IntensityArray, MzArray, PrecursorCharge, PrecursorMz
from instanovo.utils.metrics import Metrics, isotope_error_bounds
from instanovo.utils.pretrained import pretrained_models
from instanovo.utils.residues import ResidueSet

KoinaOutput = dict[str, NDArray[Any]]
Tokens = list[str]

# The outputs with one value per spectrum. The others have one value per beam.
SPECTRUM_OUTPUTS = (
    "predictions",
    "predictions_tokenised",
    "token_log_probs",
    "log_probs",
    "confidence",
    "delta_mass_ppm",
)
REFINEMENT_OUTPUTS = (
    "instanovo_predictions",
    "instanovo_log_probs",
    "instanovo_confidence",
)


def load_inference_config(overrides: Sequence[str] = ()) -> dict[str, Any]:
    """The inference config InstaNovo ships for its latest release (`v1.3.0`), as a plain dict.

    Args:
        overrides: Hydra overrides, such as ``num_beams=1``.

    Returns:
        The resolved config.
    """
    # pylint: disable=import-outside-toplevel
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(
        config_dir=DEFAULT_INFERENCE_CONFIG_PATH, version_base=None
    ):
        config = compose(
            config_name=DEFAULT_INFERENCE_CONFIG_NAME, overrides=list(overrides)
        )
    return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]


def load_model(
    model_cls: type[InstaNovo] | type[InstaNovoPlus],
    model_type: str,
    model: str,
    force_fp32: bool = False,
) -> tuple[Any, Any]:
    """Load a model id from InstaNovo's `models.json`, or a checkpoint path.

    A model id's checkpoint is read from `INSTANOVO_CHECKPOINT_DIR` when it is there, as in the Koina
    InstaNovo image, otherwise downloaded to InstaNovo's cache.

    Args:
        model_cls: `InstaNovo` or `InstaNovoPlus`.
        model_type: Its section of `models.json`, `transformer` or `diffusion`.
        model: A model id or a checkpoint path.
        force_fp32: Embed peaks in float32, for devices without float64.

    Returns:
        The model and its config.
    """
    override = {"peak_embedding_dtype": "float32"} if force_fp32 else None
    if model not in model_cls.get_pretrained():
        return model_cls.load(model, override_config=override)
    checkpoint_dir = os.environ.get("INSTANOVO_CHECKPOINT_DIR")
    if checkpoint_dir:
        file_name = urlsplit(
            pretrained_models(model_type)[model]["remote"]
        ).path.rsplit("/", 1)[-1]
        path = Path(checkpoint_dir) / file_name
        if path.is_file():
            return model_cls.load(str(path), override_config=override)
    return model_cls.from_pretrained(model, override_config=override)


@dataclass(frozen=True)
class ServingConfig:
    """Settings of a Koina InstaNovo endpoint. Defaults come from `load_inference_config`."""

    instanovo_model: str
    instanovo_plus_model: str
    num_beams: int
    max_length: int
    max_charge: int
    precursor_tolerance_ppm: float
    isotope_error_range: tuple[int, int]
    suppressed_residues: tuple[str, ...]
    suppress_only_known_residues: bool
    residue_remapping: dict[str, str] = field(default_factory=dict)
    refine_all: bool = False
    refine_threshold: float = 0.9
    filter_precursor_ppm: float = 20.0
    centroid_profile_spectra: bool = True
    use_kv_cache: bool = True
    force_fp32: bool = False
    fp16: bool = True
    device: str | None = None

    @classmethod
    def from_instanovo_config(
        cls, config: dict[str, Any] | None = None, **overrides: Any
    ) -> "ServingConfig":
        """Settings from an InstaNovo inference config, by default the one `load_inference_config` returns."""
        config = load_inference_config() if config is None else config
        values = {
            "instanovo_model": config["instanovo_model"],
            "instanovo_plus_model": config["instanovo_plus_model"],
            "num_beams": int(config["num_beams"]),
            "max_length": int(config["max_length"]),
            "max_charge": int(config["max_charge"]),
            "precursor_tolerance_ppm": float(config["precursor_tolerance_ppm"]),
            "isotope_error_range": tuple(
                isotope_error_bounds(config["isotope_error_range"])
            ),
            "suppressed_residues": tuple(config.get("suppressed_residues") or ()),
            "suppress_only_known_residues": bool(
                config.get("suppress_only_known_residues", False)
            ),
            "residue_remapping": dict(config.get("residue_remapping") or {}),
            "refine_all": bool(config["refine_all"]),
            "refine_threshold": float(config["refine_threshold"]),
            "filter_precursor_ppm": float(config["filter_precursor_ppm"]),
            "centroid_profile_spectra": bool(config["centroid_profile_spectra"]),
            "use_kv_cache": bool(config["use_kv_cache"]),
            "force_fp32": bool(config["force_fp32"]),
            "fp16": config["precision"] == "fp16",
        }
        values.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
        return cls(**values)

    @property
    def max_isotope(self) -> int:
        """The largest isotope error the decoders allow for."""
        return max(self.isotope_error_range)

    def suppressed_residues_for(self, residue_set: ResidueSet) -> list[str]:
        """The suppressed residues for a model, as `instanovo predict` passes them to its decoders."""
        residues = list(self.suppressed_residues)
        if self.suppress_only_known_residues:
            residues = [residue for residue in residues if residue in residue_set]
        return residues


def select_device(device: str | None = None) -> torch.device:
    """The requested device, or CUDA when available, otherwise the CPU."""
    if device and device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tokens_to_proforma(tokens: Tokens) -> str:
    """A prediction as ProForma, its N-terminal modifications written as one group before a hyphen.

    The same as `instanovo predict` writes, e.g. ``[UNIMOD:5]-PEPTIDE``.
    """
    index = 0
    while index < len(tokens) and ResidueSet.is_standalone_modification(tokens[index]):
        index += 1
    if index == 0:
        return "".join(tokens)
    return "".join(tokens[:index]) + "-" + "".join(tokens[index:])


def is_residueless(tokens: Tokens) -> bool:
    """Whether a prediction has tokens but no residue, i.e. N-terminal modifications only."""
    return bool(tokens) and all(not token or not token[0].isalpha() for token in tokens)


def _as_tokens(sequence: Tokens | str | None, residue_set: ResidueSet) -> Tokens:
    if sequence is None:
        return []
    if isinstance(sequence, str):
        return residue_set.tokenize(sequence) if sequence else []
    return [token for token in sequence if token]


def _batch_vector(
    values: NDArray[Any], name: str, batch_size: int, dtype: Any
) -> NDArray[Any]:
    values = np.asarray(values, dtype=dtype)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim == 0:
        values = np.repeat(values[None], batch_size)
    if values.shape != (batch_size,):
        raise ValueError(
            f"{name} must have shape [{batch_size}] or [{batch_size}, 1], got {values.shape}."
        )
    return values


@dataclass
class SpectraBatch:
    """A request's spectra, unpadded, with the rows InstaNovo can predict."""

    mz: list[NDArray[np.float32]]
    intensity: list[NDArray[np.float32]]
    precursor_mz: NDArray[np.float32]
    precursor_charge: NDArray[np.int64]
    valid: NDArray[np.bool_]

    @classmethod
    def from_padded(
        cls,
        mz_array: NDArray[Any],
        intensity_array: NDArray[Any],
        precursor_mz: NDArray[Any],
        precursor_charge: NDArray[Any],
        num_peaks: NDArray[Any] | None,
        max_charge: int,
    ) -> "SpectraBatch":
        """Unpad a Koina request. A spectrum without peaks, precursor m/z or a charge from 1 to `max_charge` is invalid."""
        mz_array = np.asarray(mz_array, dtype=np.float32)
        intensity_array = np.asarray(intensity_array, dtype=np.float32)
        if mz_array.ndim == 1:
            mz_array, intensity_array = mz_array[None, :], intensity_array[None, :]
        if mz_array.ndim != 2 or mz_array.shape != intensity_array.shape:
            raise ValueError(
                f"mz_array and intensity_array must be rank-2 with identical shapes, got {mz_array.shape} and {intensity_array.shape}."
            )
        batch_size, max_peaks = mz_array.shape
        precursor_mz = _batch_vector(
            precursor_mz, "precursor_mz", batch_size, np.float32
        )
        precursor_charge = _batch_vector(
            precursor_charge, "precursor_charge", batch_size, np.int64
        )
        if num_peaks is None:
            counts = np.full(batch_size, max_peaks, dtype=np.int64)
        else:
            counts = np.clip(
                _batch_vector(num_peaks, "num_peaks", batch_size, np.int64),
                0,
                max_peaks,
            )
        mz = [mz_array[i, : counts[i]] for i in range(batch_size)]
        intensity = [intensity_array[i, : counts[i]] for i in range(batch_size)]
        valid = (
            (counts > 0)
            & (precursor_mz > 0)
            & (precursor_charge >= 1)
            & (precursor_charge <= max_charge)
        )
        return cls(mz, intensity, precursor_mz, precursor_charge, valid)

    def __len__(self) -> int:
        return len(self.mz)

    def rows(self) -> list[dict[str, Any]]:
        """The valid spectra, as rows for an InstaNovo data processor."""
        return [
            {
                MzArray.COLUMN_NAME: self.mz[i],
                IntensityArray.COLUMN_NAME: self.intensity[i],
                PrecursorMz.COLUMN_NAME: float(self.precursor_mz[i]),
                PrecursorCharge.COLUMN_NAME: int(self.precursor_charge[i]),
            }
            for i in np.flatnonzero(self.valid)
        ]


class _KoinaModel:
    """Batching, precision and output formatting shared by the endpoints."""

    def __init__(
        self, config: ServingConfig, residue_set: ResidueSet, model_max_charge: int
    ) -> None:
        if config.num_beams < 1:
            raise ValueError("num_beams must be at least 1.")
        self.config = config
        self.device = select_device(config.device)
        self.residue_set = residue_set
        # As `instanovo predict`, a configured max_charge above the model's is capped at the model's.
        self.max_charge = min(config.max_charge, model_max_charge)
        self.metrics = Metrics(
            residue_set, isotope_error_range=list(config.isotope_error_range)
        )

    def _autocast(self) -> Any:
        # `instanovo predict` runs the models in fp16 on CUDA (`precision: fp16`), fp32 elsewhere.
        if self.device.type == "cuda" and self.config.fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _collate(
        self, processor: TransformerDataProcessor, batch: SpectraBatch
    ) -> dict[str, Any]:
        rows = batch.rows()
        processed = [
            processor.process_row(row)
            | {
                PrecursorMz.COLUMN_NAME: row[PrecursorMz.COLUMN_NAME],
                PrecursorCharge.COLUMN_NAME: row[PrecursorCharge.COLUMN_NAME],
            }
            for row in rows
        ]
        collated = processor.collate_fn(processed)
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in collated.items()
        }

    def _processor_kwargs(self, model_config: Any) -> dict[str, Any]:
        return {
            "n_peaks": model_config.get("n_peaks", 200),
            "min_mz": model_config.get("min_mz", 50.0),
            "max_mz": model_config.get("max_mz", 2500.0),
            "min_intensity": model_config.get("min_intensity", 0.01),
            "remove_precursor_tol_da": model_config.get("remove_precursor_tol_da", 2.0),
            "use_spectrum_utils": False,
            "annotated": False,
            "centroid_profile_spectra": self.config.centroid_profile_spectra,
        }

    def format_outputs(
        self, batch: SpectraBatch, decoded: dict[str, Any]
    ) -> KoinaOutput:
        """Koina outputs for every spectrum of a request, from the decoder's results for its valid spectra.

        An invalid spectrum, or one without a prediction, has an empty prediction, log probability -inf,
        confidence 0 and delta_mass_ppm NaN.
        """
        size, beams = len(batch), self.config.num_beams
        out: KoinaOutput = {
            "predictions": np.full(size, "", dtype=object),
            "predictions_tokenised": np.full(size, "", dtype=object),
            "token_log_probs": np.full(size, "[]", dtype=object),
            "log_probs": np.full(size, -np.inf, dtype=np.float32),
            "confidence": np.zeros(size, dtype=np.float32),
            "delta_mass_ppm": np.full(size, np.nan, dtype=np.float32),
            "beam_predictions": np.full((size, beams), "", dtype=object),
            "beam_predictions_tokenised": np.full((size, beams), "", dtype=object),
            "beam_token_log_probs": np.full((size, beams), "[]", dtype=object),
            "beam_log_probs": np.full((size, beams), -np.inf, dtype=np.float32),
            "beam_confidence": np.zeros((size, beams), dtype=np.float32),
            "beam_delta_mass_ppm": np.full((size, beams), np.nan, dtype=np.float32),
        }
        for position, row in enumerate(np.flatnonzero(batch.valid)):
            mz, charge = float(batch.precursor_mz[row]), int(
                batch.precursor_charge[row]
            )
            self._fill(
                out,
                row,
                None,
                decoded["predictions"][position],
                decoded["prediction_log_probability"][position],
                _token_scores(decoded, "prediction_token_log_probabilities", position),
                mz,
                charge,
            )
            for beam in range(beams):
                if f"predictions_beam_{beam}" in decoded:
                    sequence = decoded[f"predictions_beam_{beam}"][position]
                    log_prob = decoded[f"predictions_log_probability_beam_{beam}"][
                        position
                    ]
                    token_scores = _token_scores(
                        decoded,
                        f"predictions_token_log_probabilities_beam_{beam}",
                        position,
                    )
                elif beam == 0:
                    sequence = decoded["predictions"][position]
                    log_prob = decoded["prediction_log_probability"][position]
                    token_scores = _token_scores(
                        decoded, "prediction_token_log_probabilities", position
                    )
                else:
                    continue
                self._fill(out, row, beam, sequence, log_prob, token_scores, mz, charge)
        return out

    def _fill(
        self,
        out: KoinaOutput,
        row: int,
        beam: int | None,
        sequence: Tokens | str | None,
        log_prob: float,
        token_scores: list[float] | None,
        mz: float,
        charge: int,
    ) -> None:
        tokens = _as_tokens(sequence, self.residue_set)
        if not tokens or is_residueless(tokens):
            return
        prefix, index = ("", row) if beam is None else ("beam_", (row, beam))
        log_prob = float(log_prob)
        out[f"{prefix}predictions"][index] = tokens_to_proforma(tokens)
        out[f"{prefix}predictions_tokenised"][index] = ", ".join(tokens)
        out[f"{prefix}token_log_probs"][index] = json.dumps(
            [float(score) for score in token_scores or []]
        )
        out[f"{prefix}log_probs"][index] = log_prob
        out[f"{prefix}confidence"][index] = (
            math.exp(log_prob) if math.isfinite(log_prob) else 0.0
        )
        out[f"{prefix}delta_mass_ppm"][index] = self.metrics.precursor_delta_ppm(
            tokens, mz, charge
        )


def _token_scores(
    decoded: dict[str, Any], key: str, position: int
) -> list[float] | None:
    values = decoded.get(key)
    if values is None:
        return None
    return values[position]


class TransformerKoinaModel(_KoinaModel):
    """The InstaNovo transformer, decoding with beam search (greedy for one beam)."""

    def __init__(
        self, model: InstaNovo, model_config: Any, config: ServingConfig
    ) -> None:
        super().__init__(config, model.residue_set, model_config.get("max_charge", 10))
        self.model = model.to(self.device).eval()
        self.residue_set.update_remapping(config.residue_remapping)
        self.processor = TransformerDataProcessor(
            self.residue_set, **self._processor_kwargs(model_config)
        )
        decoder_cls = BeamSearchDecoder if config.num_beams > 1 else GreedyDecoder
        self.decoder: Decoder = decoder_cls(
            self.model,
            suppressed_residues=config.suppressed_residues_for(self.residue_set),
            float_dtype=torch.float32 if config.force_fp32 else torch.float64,
            use_kv_cache=config.use_kv_cache,
        )

    @classmethod
    def from_pretrained(cls, config: ServingConfig) -> "TransformerKoinaModel":
        """Load `config.instanovo_model`, a model id from InstaNovo's `models.json` or a checkpoint path."""
        model, model_config = load_model(
            InstaNovo, "transformer", config.instanovo_model, config.force_fp32
        )
        return cls(model, model_config, config)

    def decode(self, batch: SpectraBatch) -> tuple[dict[str, Any], dict[str, Any]]:
        """The decoder's results for the valid spectra of a batch, and the collated batch."""
        collated = self._collate(self.processor, batch)
        with torch.inference_mode(), self._autocast():
            decoded = self.decoder.decode(
                spectra=collated["spectra"],
                precursors=collated["precursors"],
                beam_size=self.config.num_beams,
                max_length=self.config.max_length,
                precursor_tolerance_ppm=self.config.precursor_tolerance_ppm,
                max_isotope=self.config.max_isotope,
                return_beam=self.config.num_beams > 1,
            )
        return decoded, collated

    def score(
        self, sequences: Sequence[Tokens | str | None], collated: dict[str, Any]
    ) -> list[float]:
        """The transformer's log probability of each sequence on its spectrum, -inf for no sequence."""
        texts = ["".join(s) if isinstance(s, list) else (s or "") for s in sequences]
        scored = [i for i, text in enumerate(texts) if text]
        out = [float("-inf")] * len(texts)
        if scored:
            index = torch.tensor(scored, device=self.device)
            with torch.inference_mode(), self._autocast():
                scores = self.model.score_sequences(
                    [texts[i] for i in scored],
                    spectra=collated["spectra"].index_select(0, index),
                    precursors=collated["precursors"].index_select(0, index),
                    spectra_mask=collated["spectra_mask"].index_select(0, index),
                )
            for i, score in zip(scored, scores.tolist(), strict=True):
                out[i] = float(score)
        return out

    def predict(
        self,
        mz_array: NDArray[Any],
        intensity_array: NDArray[Any],
        precursor_mz: NDArray[Any],
        precursor_charge: NDArray[Any],
        num_peaks: NDArray[Any] | None = None,
    ) -> KoinaOutput:
        """Predict a peptide for each spectrum of a padded batch."""
        batch = SpectraBatch.from_padded(
            mz_array,
            intensity_array,
            precursor_mz,
            precursor_charge,
            num_peaks,
            self.max_charge,
        )
        if not batch.valid.any():
            return self.format_outputs(
                batch, {"predictions": [], "prediction_log_probability": []}
            )
        decoded, _ = self.decode(batch)
        return self.format_outputs(batch, decoded)


class DiffusionKoinaModel(_KoinaModel):
    """InstaNovo+, the diffusion model, predicting from noise or refining given predictions."""

    def __init__(
        self, model: InstaNovoPlus, model_config: Any, config: ServingConfig
    ) -> None:
        super().__init__(config, model.residue_set, model_config.get("max_charge", 10))
        self.model = model.to(self.device).eval()
        self.residue_set.update_remapping(config.residue_remapping)
        self.max_length = model_config.get("max_length", 40)
        self.processor = DiffusionDataProcessor(
            self.residue_set,
            reverse_peptide=False,
            add_eos=False,
            peptide_pad_length=self.max_length,
            peptide_pad_value=self.residue_set.PAD_INDEX,
            **self._processor_kwargs(model_config),
        )
        self.decoder = DiffusionDecoder(
            model=self.model,
            suppressed_residues=config.suppressed_residues_for(self.residue_set),
        )

    @classmethod
    def from_pretrained(cls, config: ServingConfig) -> "DiffusionKoinaModel":
        """Load `config.instanovo_plus_model`, a model id from InstaNovo's `models.json` or a checkpoint path."""
        model, model_config = load_model(
            InstaNovoPlus, "diffusion", config.instanovo_plus_model, config.force_fp32
        )
        return cls(model, model_config, config)

    def encode_refinement(
        self, sequences: Sequence[Tokens | str | None]
    ) -> torch.Tensor:
        """Predictions to refine, encoded and padded as InstaNovo+ takes them."""
        encodings = []
        for sequence in sequences:
            tokens = self.residue_set.tokenize(sequence) if sequence else []
            encoding = self.residue_set.encode(
                tokens, add_eos=False, return_tensor="pt"
            )[: self.max_length]
            padded = torch.full(
                (max(self.max_length, encoding.shape[0]),),
                self.residue_set.PAD_INDEX,
                dtype=encoding.dtype,
            )
            padded[: encoding.shape[0]] = encoding
            encodings.append(padded)
        padded_batch, _ = DiffusionDataProcessor._pad_and_mask(
            encodings
        )  # pylint: disable=protected-access
        return padded_batch.to(self.device)

    def decode(
        self, collated: dict[str, Any], initial_sequence: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """InstaNovo+'s results for a collated batch, refining `initial_sequence` when given."""
        with torch.inference_mode(), self._autocast():
            return self.decoder.decode(
                spectra=collated["spectra"],
                precursors=collated["precursors"],
                spectra_padding_mask=collated["spectra_mask"],
                initial_sequence=initial_sequence,
                beam_size=self.config.num_beams,
                precursor_tolerance_ppm=self.config.precursor_tolerance_ppm,
                max_isotope=self.config.max_isotope,
                return_beam=self.config.num_beams > 1,
            )

    def predict(
        self,
        mz_array: NDArray[Any],
        intensity_array: NDArray[Any],
        precursor_mz: NDArray[Any],
        precursor_charge: NDArray[Any],
        num_peaks: NDArray[Any] | None = None,
    ) -> KoinaOutput:
        """Predict a peptide for each spectrum of a padded batch with InstaNovo+ alone."""
        batch = SpectraBatch.from_padded(
            mz_array,
            intensity_array,
            precursor_mz,
            precursor_charge,
            num_peaks,
            self.max_charge,
        )
        if not batch.valid.any():
            return self.format_outputs(
                batch, {"predictions": [], "prediction_log_probability": []}
            )
        decoded = self.decode(self._collate(self.processor, batch))
        return self.format_outputs(batch, decoded)


class InstaNovoWithRefinementKoinaModel(_KoinaModel):
    """The transformer's predictions refined by InstaNovo+, as `instanovo predict --with-refinement`.

    Without `refine_all`, a refinement that no longer fits the precursor is replaced by the transformer's prediction
    when that fits, has a confidence below `refine_threshold` and a higher log probability than the refinement. The
    final log probability is the transformer's score of the reported sequence, so confidences are on one scale.
    """

    def __init__(
        self,
        transformer: TransformerKoinaModel,
        diffusion: DiffusionKoinaModel,
        config: ServingConfig,
    ) -> None:
        if (
            transformer.residue_set.index_to_residue
            != diffusion.residue_set.index_to_residue
        ):
            raise ValueError("Transformer and diffusion residue sets do not match.")
        super().__init__(config, transformer.residue_set, transformer.max_charge)
        self.transformer = transformer
        self.diffusion = diffusion
        self.log_refine_threshold = math.log(config.refine_threshold)

    @classmethod
    def from_pretrained(
        cls, config: ServingConfig
    ) -> "InstaNovoWithRefinementKoinaModel":
        """Load both models of `config`."""
        return cls(
            TransformerKoinaModel.from_pretrained(config),
            DiffusionKoinaModel.from_pretrained(config),
            config,
        )

    def _keep_unrefined(
        self,
        decoded: dict[str, Any],
        unrefined: list[Tokens],
        unrefined_log_probs: list[float],
        collated: dict[str, Any],
    ) -> None:
        precursors = collated["precursors"].cpu()
        for i, (tokens, log_prob) in enumerate(
            zip(unrefined, unrefined_log_probs, strict=True)
        ):
            matches, _ = self.metrics.matches_precursor(
                tokens,
                float(precursors[i, 2]),
                int(precursors[i, 1]),
                precursor_tolerance_ppm=self.config.filter_precursor_ppm,
            )
            if (
                log_prob < self.log_refine_threshold
                and matches > decoded["meets_precursor"][i]
                and log_prob > decoded["prediction_log_probability"][i]
            ):
                decoded["meets_precursor"][i] = matches
                decoded["predictions"][i] = tokens
                decoded["prediction_log_probability"][i] = log_prob

    def predict(
        self,
        mz_array: NDArray[Any],
        intensity_array: NDArray[Any],
        precursor_mz: NDArray[Any],
        precursor_charge: NDArray[Any],
        num_peaks: NDArray[Any] | None = None,
    ) -> KoinaOutput:
        """Predict with the transformer, then refine its predictions with InstaNovo+."""
        batch = SpectraBatch.from_padded(
            mz_array,
            intensity_array,
            precursor_mz,
            precursor_charge,
            num_peaks,
            self.max_charge,
        )
        empty = {"predictions": [], "prediction_log_probability": []}
        if not batch.valid.any():
            return self._with_instanovo(
                self.format_outputs(batch, empty),
                self.transformer.format_outputs(batch, empty),
            )

        transformer_decoded, collated = self.transformer.decode(batch)
        initial = self.diffusion.encode_refinement(transformer_decoded["predictions"])
        # The transformer's predictions as InstaNovo+ reads them, truncated to its max length.
        unrefined = [
            self.diffusion.residue_set.decode(sequence, reverse=False)
            for sequence in initial
        ]
        decoded = self.diffusion.decode(collated, initial_sequence=initial)
        if not self.config.refine_all:
            self._keep_unrefined(
                decoded,
                unrefined,
                list(transformer_decoded["prediction_log_probability"]),
                collated,
            )
        decoded.pop("meets_precursor", None)
        decoded["prediction_log_probability"] = self.transformer.score(
            decoded["predictions"], collated
        )
        return self._with_instanovo(
            self.format_outputs(batch, decoded),
            self.transformer.format_outputs(batch, transformer_decoded),
        )

    @staticmethod
    def _with_instanovo(
        output: KoinaOutput, transformer_output: KoinaOutput
    ) -> KoinaOutput:
        output["instanovo_predictions"] = transformer_output["predictions"]
        output["instanovo_log_probs"] = transformer_output["log_probs"]
        output["instanovo_confidence"] = transformer_output["confidence"]
        return output
