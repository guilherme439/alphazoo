import io
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SerializedModelHost:
    """A `ModelHost` reduced to a picklable payload for transport to another process.

    The scripted model travels as TorchScript bytes (`torch.jit.save`), since a
    `ScriptModule` cannot be pickled directly.
    """
    model_bytes: bytes
    is_recurrent: bool
    training: bool
    device: Optional[str]


class ModelHost:
    """Owns a network as a TorchScript module and exposes forward / weight access.

    Every model is compiled to TorchScript on construction, so a host produced
    from a live network and one reconstructed from a saved checkpoint are the
    same kind of object. `is_recurrent` is supplied by the caller rather than
    derived from the class, because a scripted module no longer carries it.
    """

    def __init__(
        self,
        model: nn.Module,
        is_recurrent: bool,
        training: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self._device: str = device or self._auto_device()
        self._is_recurrent = is_recurrent
        self._training = training
        self.model: torch.jit.ScriptModule = self._compile(model.to(self._device))
        if training:
            self.model.train()
        else:
            self.model.eval()

    @classmethod
    def deserialize(cls, payload: SerializedModelHost) -> "ModelHost":
        model = torch.jit.load(io.BytesIO(payload.model_bytes), map_location=payload.device)
        return cls(model, is_recurrent=payload.is_recurrent, training=payload.training, device=payload.device)

    def serialize(self) -> SerializedModelHost:
        """Reduce this host to bytes that reconstruct it via `deserialize`."""
        buffer = io.BytesIO()
        torch.jit.save(self.model, buffer)
        return SerializedModelHost(
            model_bytes=buffer.getvalue(),
            is_recurrent=self._is_recurrent,
            training=self._training,
            device=self._device,
        )

    def device(self) -> str:
        return self._device

    def device_name(self) -> str:
        if self._device.startswith("cuda"):
            return torch.cuda.get_device_name(self._device)
        return self._device

    def is_recurrent(self) -> bool:
        return self._is_recurrent

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        state = state.to(self._device)
        if self._training:
            return self.model(state)
        with torch.no_grad():
            return self.model(state)

    def recurrent_forward(
        self,
        state: Tensor,
        iters_to_do: int,
        interim_thought: Optional[Tensor] = None,
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        state = state.to(self._device)
        if self._training:
            return self.model(state, iters_to_do, interim_thought)  # type: ignore[call-arg]
        with torch.no_grad():
            return self.model(state, iters_to_do, interim_thought)  # type: ignore[call-arg]

    def get_state_dict(self, device: str = "cpu") -> dict:
        return {k: v.to(device) for k, v in self.model.state_dict().items()}

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        self.model.load_state_dict(state_dict, strict=strict)

    @staticmethod
    def _compile(model: nn.Module) -> torch.jit.ScriptModule:
        if isinstance(model, torch.jit.ScriptModule):
            return model
        try:
            return torch.jit.script(model)
        except Exception as exc:
            raise TypeError(
                "model could not be TorchScript-compiled. alphazoo hosts every network as "
                "TorchScript; make the module scriptable (typed forward, no unscriptable "
                "constructs such as custom autograd.Function)."
            ) from exc

    @staticmethod
    def _auto_device() -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"
