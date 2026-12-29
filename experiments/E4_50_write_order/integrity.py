"""E4.50 cross-stage provenance. No target video or run outcomes are needed."""
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SHAPE, check, digest, read
from experiments.E4_30_decode.score import load_video
from scripts.write_jobs import key


def native_bytes(array):
    """Recover the exact native BF16 bits from a lossless FP32 storage array."""
    check(array.dtype == np.float32 and array.flags.c_contiguous and
          np.isfinite(array).all(), "invalid storage array")
    words = array.view(np.uint32)
    check(not np.any(words & 65535), "endpoint is not BF16-exact")
    return (words >> 16).astype(np.uint16).tobytes()


def exact_endpoint(data, event):
    pin = event["saved"]["final"]
    check(Path(event["file"]).name == event["file"], "endpoint name")
    array = read(data/event["file"], SHAPE, np.float32, pin["digest"])
    check(digest(array) == pin["array"] and
          digest(native_bytes(array)) == pin["native"] == event["trace"][-1]["after"],
          "native endpoint mismatch")
    return array


def endpoint_record(records, k):
    data, event = records[k]
    check(k == key(event), "mismatched lookup")
    alias = event["alias"]
    if alias is not None:
        check(alias == 0 and k[3:] == (1, "history"), "unexpected alias")
        root = (*k[:3], 0, "history")
        other_data, basic = records[root]
        check(data == other_data and key(basic) == root and basic["alias"] is None and
              all(event[f] == basic[f] for f in ("noise", "offset", "measured", "text",
                                                 "code", "view_x", "noise_seed")),
              "alias changed its model inputs")
        event = basic
    return data, event


def binding(first, inputs, sources, data=None):
    """Match natural input order, second segment identity and exact RGB digest."""
    check(first["inputs"] == inputs, "different generation seals")
    for record in first["rows"]:
        k = key(record)
        _, event = endpoint_record(sources, k)
        check(record["alias"] == sources[k][1]["alias"] and
              record["last_z"] == event["saved"]["final"]["native"], "wrong terminal latent")
        if data is not None:
            check(Path(record["file"]).name == record["file"], "unsafe filename")
            load_video(data, record)
