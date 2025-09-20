from functools import partial
import torch
import torch.nn.functional as F
from torch import nn
from math import ceil, floor

def complex_matmul(a, b, groups=1):
	"""Multiplies two complex-valued tensors (real+imag split) in frequency domain."""
	# a: [batch_size, in_channels, *spatial_dims, 2]
	# b: [out_channels, in_channels // groups, *spatial_dims, 2]
	a_real, a_imag = a[..., 0], a[..., 1]
	b_real, b_imag = b[..., 0], b[..., 1]
	
	# Get dimensions
	batch_size = a.size(0)
	in_channels = a.size(1)
	out_channels = b.size(0)
	spatial_dims = a.shape[2:-1]
	
	# Compute channels per group
	channels_per_group = in_channels // groups
	
	# Reshape a to [batch_size, groups, channels_per_group, *spatial_dims]
	a_real = a_real.view(batch_size, groups, channels_per_group, *spatial_dims)
	a_imag = a_imag.view(batch_size, groups, channels_per_group, *spatial_dims)
	
	# Reshape b to [out_channels, channels_per_group, *spatial_dims]
	b_real = b_real.view(out_channels, channels_per_group, *spatial_dims)
	b_imag = b_imag.view(out_channels, channels_per_group, *spatial_dims)
	
	# Expand b to match a for element-wise multiplication
	b_real = b_real.view(1, out_channels, channels_per_group, *spatial_dims).expand(batch_size, -1, -1, *[-1] * len(spatial_dims))
	b_imag = b_imag.view(1, out_channels, channels_per_group, *spatial_dims).expand(batch_size, -1, -1, *[-1] * len(spatial_dims))
	
	# Element-wise complex multiplication
	# (a + bi)(c + di) = (ac - bd) + (ad + bc)i
	real = a_real * b_real - a_imag * b_imag
	imag = a_real * b_imag + a_imag * b_real
	
	# Combine real and imaginary parts
	c = torch.stack([real, imag], dim=-1)
	
	# Reshape to [batch_size, out_channels, *spatial_dims, 2]
	new_shape = [batch_size, out_channels] + list(spatial_dims) + [2]
	return c.view(*new_shape)

def to_ntuple(val, n):
	"""Casts to a tuple with length 'n'."""
	if hasattr(val, "__iter__"):
		out = tuple(val)
		if len(out) == n:
			return out
		else:
			raise ValueError("Cannot cast tuple of length {} to length {}.".format(len(out), n))
	else:
		return (val,) * n

def apply_dilation(kernel, dilation_, n):
	"""
	Apply dilation to the kernel by inserting zeros according to dilation factors.
	
	Args:
		kernel: Input kernel tensor of shape [out_channels, in_channels // groups, *kernel_sizes]
		dilation_: Tuple of dilation factors for each spatial dimension
		n: Number of spatial dimensions
	
	Returns:
		Dilated kernel tensor
	"""
	kernel_size = kernel.size()[2:]
	new_size = [(k - 1) * d + 1 for k, d in zip(kernel_size, dilation_)]
	new_kernel = torch.zeros(kernel.size(0), kernel.size(1), *new_size, 
							device=kernel.device, dtype=kernel.dtype)
	
	# Copy kernel elements to dilated positions
	idx = tuple(slice(None, None, d) for d in dilation_)
	new_kernel[(slice(None), slice(None)) + idx] = kernel
	
	return new_kernel

def fft_conv(
	signal,
	kernel,
	bias=None,
	padding=0,
	padding_mode="constant",
	stride=1,
	dilation=1,
	groups=1,
):
	"""Performs N-d convolution of Tensors using FFT (compat with PyTorch<=1.4)."""
	# Validate input dimensions
	if signal.dim() < 2:
		raise ValueError("Signal must have at least 2 dimensions (batch, channels, *spatial). Got: {}".format(signal.dim()))
	
	n = signal.dim() - 2
	if n < 1:
		raise ValueError("Signal must have at least 1 spatial dimension. Got: {}".format(signal.dim()))
	
	# Ensure signal is a floating-point tensor
	if not signal.is_floating_point():
		signal = signal.float()
	
	stride_ = to_ntuple(stride, n)
	dilation_ = to_ntuple(dilation, n)
	if isinstance(padding, str):
		if padding == "same":
			if stride != 1 or dilation != 1:
				raise ValueError("stride must be 1 for padding='same'.")
			padding_ = [(k - 1) / 2 for k in kernel.shape[2:]]
		else:
			raise ValueError("Padding mode {} not supported.".format(padding))
	else:
		padding_ = to_ntuple(padding, n)
	
	offset = torch.zeros(1, 1, *dilation_, device=signal.device, dtype=signal.dtype)
	offset[(slice(None), slice(None)) + (0,) * n] = 1.0
	cutoff = tuple(slice(None, -d + 1 if d != 1 else None) for d in dilation_)
	
	# Apply dilation to kernel
	kernel = apply_dilation(kernel, dilation_, n)
	kernel = kernel[(slice(None), slice(None)) + cutoff]
	
	# Pad signal, ensuring padding values are integers
	signal_padding = [int(r(p)) for p in padding_[::-1] for r in (floor, ceil)]
	signal = F.pad(signal, signal_padding, mode=padding_mode)
	
	signal_size = signal.size()
	if signal.size(-1) % 2 != 0:
		signal = F.pad(signal, [0, 1])
	
	kernel_padding = []
	for i in reversed(range(2, signal.dim())):
		kernel_padding.extend([0, signal.size(i) - kernel.size(i)])
	padded_kernel = F.pad(kernel, kernel_padding)
	
	# FFT
	# print("signal shape:", signal.shape, "signal_ndim:", n)  # Debug
	signal_fr = torch.rfft(signal, signal_ndim=n, normalized=False, onesided=True)
	kernel_fr = torch.rfft(padded_kernel, signal_ndim=n, normalized=False, onesided=True)
	
	# Conjugate kernel
	kernel_fr[..., 1] *= -1
	output_fr = complex_matmul(signal_fr, kernel_fr, groups=groups)
	
	# Inverse FFT
	output = torch.irfft(output_fr, signal_ndim=n, signal_sizes=signal.size()[2:], normalized=False, onesided=True)
	
	# Crop output
	crop_slices = [slice(None), slice(None)]
	for i in range(2, signal.dim()):
		crop_slices.append(slice(0, (signal_size[i] - kernel.size(i) + 1), stride_[i - 2]))
	output = output[crop_slices].contiguous()
	
	if bias is not None:
		bias_shape = tuple([1, -1] + (signal.dim() - 2) * [1])
		output += bias.view(bias_shape)
	
	return output

class _FFTConv(nn.Module):
	"""Base class for PyTorch FFT convolution layers."""
	def __init__(
		self,
		in_channels,
		out_channels,
		kernel_size,
		padding=0,
		padding_mode="constant",
		stride=1,
		dilation=1,
		groups=1,
		bias=True,
		ndim=1,
	):
		super(_FFTConv, self).__init__()
		self.in_channels = in_channels
		self.out_channels = out_channels
		self.kernel_size = kernel_size
		self.padding = padding
		self.padding_mode = padding_mode
		self.stride = stride
		self.dilation = dilation
		self.groups = groups
		self.use_bias = bias
	
		if in_channels % groups != 0:
			raise ValueError(
				"'in_channels' must be divisible by 'groups'. Found: in_channels={}, groups={}.".format(
					in_channels, groups
				)
			)
		if out_channels % groups != 0:
			raise ValueError(
				"'out_channels' must be divisible by 'groups'. Found: out_channels={}, groups={}.".format(
					out_channels, groups
				)
			)
	
		kernel_size = to_ntuple(kernel_size, ndim)
		weight = torch.randn(out_channels, in_channels // groups, *kernel_size)
	
		self.weight = nn.Parameter(weight)
		if bias:
			self.bias = nn.Parameter(torch.randn(out_channels))
		else:
			self.bias = None
	
	def forward(self, signal):
		return fft_conv(
			signal,
			self.weight,
			bias=self.bias,
			padding=self.padding,
			padding_mode=self.padding_mode,
			stride=self.stride,
			dilation=self.dilation,
			groups=self.groups,
		)

FFTConv1d = partial(_FFTConv, ndim=1)
FFTConv2d = partial(_FFTConv, ndim=2)
FFTConv3d = partial(_FFTConv, ndim=3)
