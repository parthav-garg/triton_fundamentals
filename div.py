import torch 
import triton
import triton.language as tl
DEVICE = triton.runtime.driver.active.get_active_torch_device()
TORCH_DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(TORCH_DEVICE)
print("looking at device", DEVICE)
@triton.jit
def div_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis= 0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x / y
    tl.store(output_ptr + offsets, output, mask=mask)
    
def div(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x, device=TORCH_DEVICE)
    output.to(device=TORCH_DEVICE)
    print(output.device)
    print(x.device)
    assert x.device == y.device == output.device == DEVICE 
    num_elements = x.numel()
    grid = lambda meta: (triton.cdiv(num_elements, meta["BLOCK_SIZE"]), )
    div_kernel[grid](x, y, output, num_elements, BLOCK_SIZE=tl.constexpr(1024))
    return output

size = 1024 * 16
x = torch.arange(1, size, device=TORCH_DEVICE, dtype=torch.float32)
y = torch.arange(1, size, device=TORCH_DEVICE, dtype=torch.float32) * 2
o_t = x / y
o_t2 = div(x, y)
print(o_t)
print(o_t2)
print(sum(o_t - o_t2))
    