"""Triton Python backend models for the InstaNovo endpoints.

The predictions are made by `instanovo.serving.koina` of the installed `instanovo` package (1.4.0 or later), which
predicts as the `instanovo` command line does. A model's directory name names its endpoint (`InstaNovo`,
`InstaNovoWithRefinement`, ...), see `instanovo.serving.koina.ENDPOINTS`.

Settings are Hydra overrides of InstaNovo's inference config, such as `use_knapsack=true`, from, in this order:

- the size of the model's `beam_*` outputs, which sets `num_beams`,
- the `instanovo_overrides` parameter of the model's `config.pbtxt`,
- the `INSTANOVO_OVERRIDES` environment variable, for every endpoint, split as a shell splits words.

A model instance of kind `KIND_CPU` predicts on the CPU, one of kind `KIND_GPU` on its GPU. Checkpoints are read
from `INSTANOVO_CACHE_DIR`, where the Koina InstaNovo image ships them.
"""

from __future__ import annotations

import json
import os
import shlex
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils  # pylint: disable=import-error


class TritonInstaNovoModel:
    """A Triton Python backend model serving one InstaNovo endpoint."""

    def initialize(self, args: dict[str, Any]) -> None:
        """Load the endpoint the model's directory names."""
        model_config = json.loads(args["model_config"])
        self.outputs = {output["name"]: output for output in model_config["output"]}
        self.inputs = {entry["name"] for entry in model_config["input"]}

        overrides = []
        beams = {
            int(output["dims"][-1])
            for name, output in self.outputs.items()
            if name.startswith("beam_")
        }
        if len(beams) > 1:
            raise ValueError(
                f"The beam_* outputs must share one size, got {sorted(beams)}."
            )
        if beams:
            overrides.append(f"num_beams={beams.pop()}")
        parameters = model_config.get("parameters", {})
        overrides += shlex.split(
            parameters.get("instanovo_overrides", {}).get("string_value", "")
        )
        overrides += shlex.split(os.environ.get("INSTANOVO_OVERRIDES", ""))
        if args.get("model_instance_kind") == "CPU":
            overrides.append("force_cpu=true")
        else:
            import torch  # pylint: disable=import-outside-toplevel

            if torch.cuda.is_available():
                # Accelerate puts the models on the current CUDA device: this instance's.
                torch.cuda.set_device(int(args.get("model_instance_device_id", 0)))

        # pylint: disable-next=import-outside-toplevel,import-error
        from instanovo.serving.koina import KoinaEndpoint

        self.endpoint = KoinaEndpoint(args["model_name"], overrides)
        missing = set(self.outputs) - set(self.endpoint.outputs)
        if missing:
            raise ValueError(
                f"{args['model_name']} has no outputs {sorted(missing)}, "
                f"its outputs are {list(self.endpoint.outputs)}."
            )

    def execute(self, requests: list[Any]) -> list[Any]:
        """Predict a peptide, or the encoder output, for each spectrum of each request."""
        responses = []
        for request in requests:
            try:
                requested = request.requested_output_names() or list(self.outputs)
                output = self.endpoint.predict(
                    mz_array=self._input(request, "mz_array"),
                    intensity_array=self._input(request, "intensity_array"),
                    precursor_mz=self._input(request, "precursor_mz"),
                    precursor_charge=self._input(request, "precursor_charge"),
                    num_peaks=self._input(request, "num_peaks", required=False),
                    peptide_sequences=self._input(
                        request, "peptide_sequences", required=False
                    ),
                    peptide_log_probs=self._input(
                        request, "peptide_log_probs", required=False
                    ),
                )
                tensors = [
                    self._tensor(name, output[name])
                    for name in self.outputs
                    if name in requested
                ]
                responses.append(pb_utils.InferenceResponse(output_tensors=tensors))
            except ValueError as error:
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[], error=pb_utils.TritonError(str(error))
                    )
                )
        return responses

    def _input(
        self, request: Any, name: str, required: bool = True
    ) -> np.ndarray | None:
        tensor = None
        if name in self.inputs:
            tensor = pb_utils.get_input_tensor_by_name(request, name)
        if tensor is None:
            if required:
                raise ValueError(f"Missing required input tensor: {name}")
            return None
        return tensor.as_numpy()

    def _tensor(self, name: str, values: np.ndarray) -> Any:
        data_type = self.outputs[name]["data_type"]
        if values.ndim == 1:
            values = values.reshape((-1, 1))
        if data_type == "TYPE_STRING":
            values = np.vectorize(
                lambda value: str(value).encode("utf-8"), otypes=[np.object_]
            )(values)
        else:
            values = values.astype(pb_utils.triton_string_to_numpy(data_type))
        return pb_utils.Tensor(name, values)

    def finalize(self) -> None:
        """Nothing to release."""
