"""Choose direct autograd or recomputation for a multi-block mask workload."""
import torch


def recompute_mask_blocks(tensor, estimated_bytes, ceiling_bytes):
    if tensor.device.type != "cuda" or estimated_bytes > ceiling_bytes:
        return True
    # Leave room for the shared backbone backward and other GPU users. Count
    # only half the allocator's unused cache because it may be fragmented.
    device = tensor.device
    free, _ = torch.cuda.mem_get_info(device)
    unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return estimated_bytes > (free + unused // 2) // 4
