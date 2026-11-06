"""Compact, pickle-free experience storage inside an atomic policy checkpoint."""
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np


def encode_replay(memory):
    if not memory:
        return None
    states, actions, rewards, next_states, terminated, masks = zip(*memory)
    arrays = {
        "states": np.stack(states).astype(np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "next_states": np.stack(next_states).astype(np.float32),
        "terminated": np.asarray(terminated, dtype=bool),
        "masks": np.stack(masks).astype(bool),
    }
    buffer = BytesIO()
    # Low compression level reduces checkpoint pauses in the real-time game.
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in arrays.items():
            with archive.open(name+".npy", "w") as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)
    return {"format": "numpy_npz_v1", "count": len(memory), "payload": buffer.getvalue()}


def decode_replay(saved, state_size, action_size, capacity):
    if saved is None:
        return []
    if not isinstance(saved, dict) or saved.get("format") != "numpy_npz_v1":
        raise ValueError("Unsupported checkpoint replay format")
    count = saved.get("count")
    if not isinstance(count, int) or not 0 <= count <= capacity:
        raise ValueError("Checkpoint replay count exceeds capacity or is invalid")
    expected = {
        "states": ((count, state_size), np.dtype(np.float32)),
        "actions": ((count,), np.dtype(np.int64)),
        "rewards": ((count,), np.dtype(np.float32)),
        "next_states": ((count, state_size), np.dtype(np.float32)),
        "terminated": ((count,), np.dtype(bool)),
        "masks": ((count, action_size), np.dtype(bool)),
    }
    try:
        with np.load(BytesIO(saved["payload"]), allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                raise ValueError("Unexpected checkpoint replay arrays")
            arrays = {}
            for name, (shape, dtype) in expected.items():
                array = archive[name]
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"Invalid replay array: {name}")
                arrays[name] = array
        for name in ("states", "rewards", "next_states"):
            if not np.isfinite(arrays[name]).all():
                raise ValueError("Checkpoint replay contains nonfinite values")
        if ((arrays["actions"] < 0) | (arrays["actions"] >= action_size)).any():
            raise ValueError("Checkpoint replay contains invalid actions")
        if not arrays["masks"].any(axis=1).all():
            raise ValueError("Checkpoint replay contains an empty action mask")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid saved replay memory: {exc}") from exc
    return [(arrays["states"][i].copy(), int(arrays["actions"][i]), float(arrays["rewards"][i]),
             arrays["next_states"][i].copy(), bool(arrays["terminated"][i]), arrays["masks"][i].copy())
            for i in range(count)]
