"""Compare a local meta model with a pinned release and load one real tensor.

Run from the repository root: python -m policy.verify_checkpoint SmolVLA --spot
"""

from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import struct
import threading
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import quote

import requests
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .checkpoints import (
    MODELS,
    TIED_WEIGHTS,
    build_model,
    canonical_key,
    grouped_tensors,
    release,
    release_state,
)

MAX_READ = 16 << 20
DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


_http = threading.local()


def session():
    if not hasattr(_http, "client"):
        client = requests.Session()
        retry = Retry(
            total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
        )
        client.mount("https://", HTTPAdapter(max_retries=retry))
        _http.client = client
    return _http.client


def fetch(url, start, size):
    if not 0 < size <= MAX_READ:
        raise ValueError(f"Invalid metadata or spot read size {size}")
    end = start + size - 1
    with session().get(
        url,
        params={"range": f"{start}-{end}"},
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        stream=True,
        timeout=60,
    ) as response:
        response.raise_for_status()
        prefix = f"bytes {start}-{end}/"
        content_range = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not content_range.startswith(prefix):
            raise OSError(f"Server did not return the requested range: {content_range}")
        data = response.raw.read(size + 1)
        if len(data) != size:
            raise EOFError(f"Expected {size} bytes, received {len(data)}")
        return data, int(content_range[len(prefix) :])


class RemoteFile(io.RawIOBase):
    """Enough random access for zipfile to read the central directory and data.pkl."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        _, self.size = fetch(url, 0, 1)

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        remaining = self.size - self.position
        size = remaining if size < 0 else min(size, remaining)
        if size <= 0:
            return b""
        data, _ = fetch(self.url, self.position, size)
        self.position += len(data)
        return data


@dataclass
class Entry:
    shape: tuple
    dtype: torch.dtype
    url: str
    offset: int
    # ZIP storage can contain thousands of tensor views, as in FastWAM's MoT.
    storage_offset: int = 0
    stride: tuple | None = None
    encoding: str = "raw"
    chunks: list | None = None

    def tensor(self):
        count = math.prod(self.shape)
        itemsize = self.dtype.itemsize
        offset = self.offset
        if self.encoding == "zip":
            header, _ = fetch(self.url, offset, 30)
            if not header.startswith(b"PK\x03\x04"):
                raise ValueError("Expected an uncompressed local ZIP record")
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            offset += 30 + name_len + extra_len + self.storage_offset * itemsize
        if self.encoding == "dcp":
            if count * itemsize > MAX_READ:
                raise ValueError("Choose a smaller DCP spot tensor")
            result = torch.empty(self.shape, dtype=self.dtype)
            covered = torch.zeros(self.shape, dtype=torch.bool)
            for url, offset, size, starts, sizes in self.chunks:
                data, _ = fetch(url, offset, size)
                part = torch.load(
                    io.BytesIO(data), weights_only=True, map_location="cpu"
                )
                region = tuple(
                    slice(i, i + n) for i, n in zip(starts, sizes, strict=True)
                )
                if (
                    part.shape != sizes
                    or part.dtype != self.dtype
                    or covered[region].any()
                ):
                    raise ValueError("DCP chunk does not match its metadata")
                result[region] = part
                covered[region] = True
            if not covered.all():
                raise ValueError("Incomplete DCP tensor")
        else:
            if (
                self.stride is not None
                and self.stride != torch.empty(self.shape, device="meta").stride()
            ):
                raise ValueError("Choose a contiguous spot tensor")
            data, _ = fetch(self.url, offset, count * itemsize)
            result = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(
                self.shape
            )
        if tuple(result.shape) != self.shape or result.dtype != self.dtype:
            raise ValueError("Spot tensor differs from metadata")
        return result


def safe_header(url):
    raw, _ = fetch(url, 0, 8)
    (size,) = struct.unpack("<Q", raw)
    data, total = fetch(url, 8, size)
    entries = {}
    for name, spec in json.loads(data).items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        shape, dtype = tuple(spec["shape"]), DTYPES[spec["dtype"]]
        if (
            end - start != math.prod(shape) * dtype.itemsize
            or not 0 <= start <= end <= total - size - 8
        ):
            raise ValueError(f"Invalid offsets for {name}")
        entries[name] = Entry(shape, dtype, url, 8 + size + start)
    return entries


class ZipMetadata(pickle.Unpickler):
    """Decode the limited tensor/storage schema of the three published PyTorch archives."""

    def persistent_load(self, pid):
        kind, dtype, storage_key, _, _ = pid
        if kind != "storage":
            raise ValueError(f"Unknown persistent object {kind}")
        return dtype, storage_key

    def find_class(self, module, name):
        if (module, name) == ("__builtin__", "set"):
            return set
        if (module, name) == ("torch", "Size"):
            return torch.Size
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: (
                storage,
                offset,
                size,
                stride,
            )
        if module == "torch" and name in {"FloatStorage", "BFloat16Storage"}:
            return {"FloatStorage": torch.float32, "BFloat16Storage": torch.bfloat16}[
                name
            ]
        raise ValueError(f"Unknown ZIP metadata class {module}.{name}")


def zip_header(model, url):
    remote = RemoteFile(url)
    with zipfile.ZipFile(remote) as archive:
        (meta,) = (i for i in archive.namelist() if i.endswith("/data.pkl"))
        root = meta.removesuffix("data.pkl")
        if archive.read(root + "byteorder") != b"little":
            raise ValueError("Expected little-endian PyTorch weights")
        state = ZipMetadata(io.BytesIO(archive.read(meta))).load()
        state = grouped_tensors(state, release(model).get("groups"))
        if model == "FastWAM":
            state = {
                f"{group}.{k}": v
                for group in ("mot", "proprio_encoder")
                for k, v in state[group].items()
            }
        entries = {}
        for name, ((dtype, storage), offset, shape, stride) in state.items():
            info = archive.getinfo(f"{root}data/{storage}")
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Expected raw tensor storage")
            entries[name] = Entry(
                tuple(shape),
                dtype,
                url,
                info.header_offset,
                offset,
                tuple(stride),
                "zip",
            )
        return entries


class DCPMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            "torch.distributed.checkpoint.metadata": {
                "Metadata",
                "TensorStorageMetadata",
                "TensorProperties",
                "ChunkStorageMetadata",
                "MetadataIndex",
                "StorageMeta",
                "_MEM_FORMAT_ENCODING",
            },
            "torch.distributed.checkpoint.filesystem": {"_StorageInfo"},
            "torch.serialization": {"_get_layout"},
            "pathlib": {"PosixPath"},
            "torch": {"int64", "bfloat16", "float32", "Size"},
        }
        if name not in allowed.get(module, ()):
            raise ValueError(f"Unknown DCP metadata class {module}.{name}")
        return super().find_class(module, name)


def dcp_header(url, spot):
    remote = RemoteFile(url)
    metadata = DCPMetadata(io.BytesIO(remote.read())).load()
    entries = {}
    for full_name, spec in metadata.state_dict_metadata.items():
        if not full_name.startswith("net_ema."):
            continue
        name = full_name.removeprefix("net_ema.")
        if name in {
            "accum_iteration",
            "accum_train_in_hours",
            "accum_video_sample_counter",
            "accum_image_sample_counter",
        } or (name.endswith("._extra_state") and spec.size.numel() == 0):
            continue
        entries[name] = Entry(tuple(spec.size), spec.properties.dtype, "", 0)
    full_name = "net_ema." + spot
    chunks = {
        tuple(chunk.offsets): chunk
        for chunk in metadata.state_dict_metadata[full_name].chunks
    }
    entry = entries[spot]
    entry.encoding, entry.chunks = "dcp", []
    for key, record in metadata.storage_data.items():
        if key.fqn == full_name:
            chunk = chunks[tuple(key.offset)]
            shard_url = url.rsplit("/", 1)[0] + "/" + record.relative_path
            entry.chunks.append(
                (shard_url, record.offset, record.length, chunk.offsets, chunk.sizes)
            )
    return entries


def verify(name, spot=False):
    info = release(name)
    if name == "SLA":
        from .SLA.verify import verify_orbax

        return verify_orbax(info, spot)
    if name == "VFlash":
        raise ValueError(
            "No published VFlash target/drafter weights. Use load_policy with local paired files."
        )
    base = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/"
    urls = [base + quote(f) for f in info["files"]]
    if urls[0].endswith(".pt"):
        entries = {}
        for url in urls:
            shard = zip_header(name, url)
            if entries.keys() & shard.keys():
                raise ValueError("Duplicate tensor names across PyTorch archives")
            entries.update(shard)
    elif urls[0].endswith(".metadata"):
        entries = dcp_header(urls[0], info["spot"])
    else:
        entries = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for shard in pool.map(safe_header, urls):
                if entries.keys() & shard.keys():
                    raise ValueError("Duplicate tensor names across shards")
                entries.update(shard)
    with torch.device("meta"):
        model = build_model(name, device="meta")
    state = release_state(name, model)
    expected = {canonical_key(name, k): v for k, v in entries.items()}
    for source, target in TIED_WEIGHTS.get(name, {}).items():
        expected[target] = expected[source]
    missing = state.keys() - expected.keys()
    extra = expected.keys() - state.keys()
    wrong = [
        k
        for k in state.keys() & expected.keys()
        if tuple(state[k].shape) != expected[k].shape
    ]
    if missing or extra or wrong:
        raise AssertionError(
            f"Missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}, shape={sorted(wrong)[:8]}"
        )
    print(f"{name}: {len(entries)} checkpoint tensors; all keys and shapes match.")
    if spot:
        source_key = info["spot"]
        key = canonical_key(name, source_key)
        tensor = entries[source_key].tensor()
        model.load_state_dict({key: tensor}, strict=False, assign=True)
        assigned = model.state_dict()[key]
        if not torch.equal(assigned, tensor) or not torch.isfinite(assigned).all():
            raise AssertionError(key)
        print(
            f"Loaded {source_key}: {tuple(tensor.shape)} {tensor.dtype}, mean={tensor.float().mean().item():.7g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--spot", action="store_true")
    args = parser.parse_args()
    verify(args.model, args.spot)
