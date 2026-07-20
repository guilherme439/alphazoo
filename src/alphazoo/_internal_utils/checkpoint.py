import errno
import json
import logging
import os
import shutil
import tempfile
from typing import Any, Callable

import torch

logger = logging.getLogger("alphazoo")


class CheckpointUtils:

    FORMAT_VERSION = 1
    PICKLE_PROTOCOL = 5
    OPTIMIZER_FILE = "optimizer.ckpt"
    SCHEDULER_FILE = "scheduler.ckpt"
    REPLAY_BUFFER_FILE = "replay_buffer.ckpt"
    MODEL_FILE = "model.pt"
    METADATA_FILE = "metadata.json"

    @staticmethod
    def atomic_save(obj: Any, path: str) -> None:
        CheckpointUtils._atomic_write(
            path, lambda temp_path: torch.save(obj, temp_path, pickle_protocol=CheckpointUtils.PICKLE_PROTOCOL)
        )

    @staticmethod
    def write_metadata(directory: str, iteration: int) -> None:
        metadata = {"format_version": CheckpointUtils.FORMAT_VERSION, "iteration": iteration}
        metadata_path = os.path.join(directory, CheckpointUtils.METADATA_FILE)
        CheckpointUtils._atomic_write(metadata_path, lambda temp_path: CheckpointUtils._dump_json(metadata, temp_path))

    @staticmethod
    def read_metadata(directory: str) -> dict:
        metadata_path = os.path.join(directory, CheckpointUtils.METADATA_FILE)
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"No '{CheckpointUtils.METADATA_FILE}' in '{directory}'.")
        with open(metadata_path) as f:
            metadata = json.load(f)
        version = metadata.get("format_version")
        if version != CheckpointUtils.FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version {version!r} (expected {CheckpointUtils.FORMAT_VERSION})."
            )
        return metadata

    @staticmethod
    def load_component(directory: str, filename: str, map_location: str) -> Any:
        file_path = os.path.join(directory, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Checkpoint '{directory}' is missing component '{filename}'.")
        return torch.load(file_path, map_location=map_location, weights_only=False)

    # torch.jit.save/load emit a deprecation warning on Python 3.14+ pointing at torch.export.
    # Migrating is blocked: an exported program pins non-tensor forward args to their traced values,
    # so a recurrent net exported with one `iters_to_do` rejects every other value.
    @staticmethod
    def save_scripted_model(model: torch.jit.ScriptModule, path: str, is_recurrent: bool) -> None:
        """Save a TorchScript model, embedding whether it is recurrent so a reader
        knows how to call its forward without the original class."""
        extra_files = {"is_recurrent": "1" if is_recurrent else "0"}
        CheckpointUtils._atomic_write(
            path, lambda temp_path: torch.jit.save(model, temp_path, _extra_files=extra_files)
        )

    @staticmethod
    def load_scripted_model(path: str, map_location: str) -> tuple[torch.jit.ScriptModule, bool]:
        """Load a TorchScript model saved by `save_scripted_model`, returning it
        with the recurrent flag read back from the archive."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint is missing scripted model '{path}'.")
        extra_files = {"is_recurrent": ""}
        model = torch.jit.load(path, map_location=map_location, _extra_files=extra_files)
        return model, extra_files["is_recurrent"] == b"1"

    @staticmethod
    def _temp_dir() -> str:
        cache_root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        temp_dir = os.path.join(cache_root, "alphazoo", "tmp")
        os.makedirs(temp_dir, exist_ok=True)
        return temp_dir

    @staticmethod
    def _dump_json(obj: Any, path: str) -> None:
        with open(path, "w") as f:
            json.dump(obj, f)

    @staticmethod
    def _atomic_write(path: str, write_to_temp: Callable[[str], None]) -> None:
        """Write to a temp file in alphazoo's own temp directory, then rename it onto `path`.

        The rename is atomic when the temp directory and `path` share a filesystem. When they
        do not, `os.replace` raises `EXDEV`; the write then falls back to a non-atomic move.
        """
        fd, temp_path = tempfile.mkstemp(dir=CheckpointUtils._temp_dir())
        os.close(fd)
        try:
            write_to_temp(temp_path)
            try:
                os.replace(temp_path, path)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                logger.warning(
                    f"Directory is on a different filesystem; using non-atomic write to '{path}'"
                )
                shutil.move(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
