import torch

from .kernel import scatter as _scatter


def scatter(data, dim, indices, updates, reduce=None):
    """Scatter updates along dim, optionally reducing with the destination."""
    if data.device.type != "npu" or not (
        data.device == indices.device == updates.device
    ):
        raise ValueError("all tensors must be on the same Ascend NPU")
    if not -data.ndim <= dim < data.ndim:
        raise IndexError("dim is outside the input rank")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must be int32 or int64")
    if data.dtype != updates.dtype or data.dtype not in (
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError("data and updates must have the same supported dtype")
    with torch.npu.device(data.device):
        return _scatter(data, dim, indices, updates, reduce)
