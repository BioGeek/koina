"""Triton Python backend models for the InstaNovo endpoints. The predictions are made by `instanovo_koina`.

The models are configured by InstaNovo's `v1.3.0` inference config, and by these environment variables:

- `INSTANOVO_DEVICE`: `cuda`, `cpu` or `auto` (default), which uses CUDA when it is available.
- `INSTANOVO_MODEL_ID`: InstaNovo transformer model id or checkpoint path, by default `instanovo-v1.3.0`.
- `INSTANOVOPLUS_MODEL_ID`: InstaNovo+ model id or checkpoint path, by default `instanovoplus-v1.3.0-alpha`.
- `INSTANOVO_CHECKPOINT_DIR`: directory of prefetched checkpoints, set in the Koina InstaNovo image.

The number of beams is the size of the `beam_*` outputs in the model's `config.pbtxt`.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils  # pylint: disable=import-error

from instanovo_koina import (  # pylint: disable=import-error
    REFINEMENT_OUTPUTS,
    SPECTRUM_OUTPUTS,
    DiffusionKoinaModel,
    InstaNovoWithRefinementKoinaModel,
    ServingConfig,
    TransformerKoinaModel,
)

MODEL_CLASSES = {
    "transformer": TransformerKoinaModel,
    "diffusion": DiffusionKoinaModel,
    "with_refinement": InstaNovoWithRefinementKoinaModel,
}
PER_SPECTRUM = set(SPECTRUM_OUTPUTS) | set(REFINEMENT_OUTPUTS)


class TritonInstaNovoModel:
    """A Triton Python backend model running one of the InstaNovo Koina adapters."""

    MODEL_KIND = "transformer"

    def initialize(self, args: dict[str, Any]) -> None:
        """Load the model named by `MODEL_KIND`."""
        model_config = json.loads(args["model_config"])
        self.outputs = {
            output["name"]: output["data_type"] for output in model_config["output"]
        }
        beam_dims = {
            output["dims"][-1]
            for output in model_config["output"]
            if output["name"].startswith("beam_")
        }
        if len(beam_dims) != 1:
            raise ValueError(
                f"The beam_* outputs must share one size, got {sorted(beam_dims)}."
            )
        config = ServingConfig.from_instanovo_config(
            device=os.getenv("INSTANOVO_DEVICE"),
            instanovo_model=os.getenv("INSTANOVO_MODEL_ID"),
            instanovo_plus_model=os.getenv("INSTANOVOPLUS_MODEL_ID"),
            num_beams=int(beam_dims.pop()),
        )
        self.model = MODEL_CLASSES[self.MODEL_KIND].from_pretrained(config)

    def execute(self, requests: list[Any]) -> list[Any]:
        """Predict a peptide for each spectrum of each request."""
        responses = []
        for request in requests:
            try:
                output = self.model.predict(
                    mz_array=self._input(request, "mz_array"),
                    intensity_array=self._input(request, "intensity_array"),
                    precursor_mz=self._input(request, "precursor_mz"),
                    precursor_charge=self._input(request, "precursor_charge"),
                    num_peaks=self._input(request, "num_peaks"),
                )
                tensors = self._output_tensors(output, request.requested_output_names())
                responses.append(pb_utils.InferenceResponse(output_tensors=tensors))
            except ValueError as error:
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[], error=pb_utils.TritonError(str(error))
                    )
                )
        return responses

    @staticmethod
    def _input(request: Any, name: str) -> np.ndarray:
        tensor = pb_utils.get_input_tensor_by_name(request, name)
        if tensor is None:
            raise ValueError(f"Missing required input tensor: {name}")
        return tensor.as_numpy()

    def _output_tensors(
        self, output: dict[str, np.ndarray], requested: list[str] | None
    ) -> list[Any]:
        tensors = []
        for name, data_type in self.outputs.items():
            if requested and name not in requested:
                continue
            values = output[name]
            if name in PER_SPECTRUM:
                values = values.reshape((-1, 1))
            if data_type == "TYPE_STRING":
                values = np.vectorize(
                    lambda value: str(value).encode("utf-8"), otypes=[np.object_]
                )(values)
            else:
                values = values.astype(pb_utils.triton_string_to_numpy(data_type))
            tensors.append(pb_utils.Tensor(name, values))
        return tensors

    def finalize(self) -> None:
        """Nothing to release."""
