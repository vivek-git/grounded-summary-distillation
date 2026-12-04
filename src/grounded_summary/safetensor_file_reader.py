"""Read checkpoint tensors without reserving a Windows mmap paging-file allocation."""

from contextlib import ExitStack
import json
import mmap
import struct
import warnings

import torch
from torch.nn import functional as F

from .streaming_teacher import contiguous_runs


class FileTensorStore:
    _dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
               "F64": torch.float64, "I64": torch.int64, "I32": torch.int32,
               "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}

    def __init__(self, files):
        self.stack = ExitStack()
        self.entries = {}
        try:
            for path in files:
                stream = self.stack.enter_context(open(path, "rb"))
                header_size, = struct.unpack("<Q", stream.read(8))
                header = json.loads(stream.read(header_size))
                data_start = stream.tell()
                try:
                    backing = self.stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
                except OSError:
                    backing = stream
                for key, metadata in header.items():
                    if key == "__metadata__":
                        continue
                    if key in self.entries:
                        raise ValueError(f"Ambiguous checkpoint key: {key}")
                    start, end = metadata["data_offsets"]
                    self.entries[key] = (backing, data_start + start, end - start, metadata["shape"], self._dtypes[metadata["dtype"]])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def read(stream, offset, length):
        if isinstance(stream, mmap.mmap):
            return memoryview(stream)[offset:offset + length]
        data = bytearray(length)
        stream.seek(offset)
        if stream.readinto(data) != length:
            raise OSError("Incomplete checkpoint tensor")
        return data

    @staticmethod
    def view(data, dtype):
        # CPU views backed by read-only mappings are consumed by a CUDA copy or
        # concatenation. The backing view is never used as a mutation target.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            return torch.frombuffer(data, dtype=dtype)

    def tensor(self, key, device):
        stream, start, length, shape, dtype = self.entries[key]
        data = self.read(stream, start, length)
        tensor = self.view(data, dtype).reshape(shape)
        if torch.device(device).type == "cpu" and isinstance(data, memoryview):
            return tensor.clone()
        return tensor.to(device)

    def rows(self, key, input_ids, device):
        stream, start, length, shape, dtype = self.entries[key]
        unique, inverse = torch.unique(input_ids.detach().cpu().long(), sorted=True, return_inverse=True)
        row_bytes = length // shape[0]
        selected = torch.cat([self.view(self.read(stream, start + lo * row_bytes, (hi - lo) * row_bytes),
                                                dtype=dtype).reshape(hi - lo, *shape[1:])
                              for lo, hi in contiguous_runs(unique.tolist())]).to(device)
        return F.embedding(inverse.to(device), selected)

    def close(self):
        self.stack.close()
