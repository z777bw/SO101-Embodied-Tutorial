"""Check Orbax/OCDBT metadata and a single Zarr array against a JAX abstract model."""

import re
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
import requests
import tensorstore as ts
from flax import nnx, traverse_util

from .checkpoint import build


@contextmanager
def hub_ocdbt(base):
    """TensorStore 0.1.74 does not follow Hub redirects. Relay bounded reads only."""
    limit = 2 << 20

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not re.fullmatch(
                r"/(?:manifest\.ocdbt|(?:ocdbt\.process_[0-9]+/)?d/[a-f0-9]+)",
                self.path,
            ):
                self.send_error(404)
                return
            byte_range = self.headers.get("Range", "")
            if byte_range:
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", byte_range)
                if not match or not 0 < int(match[2]) - int(match[1]) + 1 <= limit:
                    self.send_error(416)
                    return
            headers = {"Accept-Encoding": "identity"}
            if byte_range:
                headers["Range"] = byte_range
            try:
                with requests.get(
                    base + self.path,
                    params={"range": byte_range},
                    headers=headers,
                    timeout=40,
                    stream=True,
                ) as response:
                    response.raise_for_status()
                    if byte_range and response.status_code != 206:
                        raise OSError("Server ignored the byte range")
                    data = response.raw.read(limit + 1)
                    if len(data) > limit:
                        raise ValueError("OCDBT metadata read exceeded 2 MiB")
                    self.send_response(response.status_code)
                    if "Content-Range" in response.headers:
                        self.send_header(
                            "Content-Range", response.headers["Content-Range"]
                        )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except (requests.RequestException, ValueError, OSError) as exc:
                self.send_error(502, str(exc))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {"driver": "ocdbt", "base": f"http://127.0.0.1:{server.server_port}/"}
        finally:
            server.shutdown()
            thread.join()


def verify_orbax(info, spot):
    base = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/params"
    model = build("meta")
    flat = traverse_util.flatten_dict(
        nnx.state(model, nnx.Param).to_pure_dict(), sep="."
    )
    with hub_ocdbt(base) as store:
        kv = ts.KvStore.open(store).result()
        paths = [key.decode() for key in kv.list().result()]
        records = {}
        for path in paths:
            for suffix, driver in (("/.zarray", "zarr"), ("/zarr.json", "zarr3")):
                if path.endswith(suffix):
                    array = path.removesuffix(suffix)
                    records[array.removeprefix("params.").removesuffix(".value")] = (
                        array,
                        driver,
                    )
        if records.keys() != flat.keys():
            raise ValueError(
                f"Different Orbax paths: {sorted(records.keys() ^ flat.keys())[:12]}"
            )
        for name, abstract in flat.items():
            path, driver = records[name]
            actual = ts.open(
                {"driver": driver, "kvstore": store, "path": path}, open=True
            ).result()
            if tuple(actual.shape) != abstract.shape:
                raise ValueError(f"{name}: {actual.shape} != {abstract.shape}")
            if spot and name == info["spot"]:
                tensor = actual.read().result()
                if not np.isfinite(tensor).all():
                    raise ValueError(name)
                import jax.numpy as jnp

                parent = model
                for part in name.split("."):
                    parent = getattr(parent, part)
                parent.value = jnp.asarray(tensor)
                np.testing.assert_array_equal(parent.value, tensor)
                print(f"Loaded {name}: {tensor.shape} {tensor.dtype}")
        if spot and info["spot"] not in records:
            raise ValueError(f"Unknown spot {info['spot']}")
        print(f"SLA: {len(records)} Orbax arrays; all keys and shapes match.")
