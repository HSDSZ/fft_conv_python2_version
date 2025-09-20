import torch
import torch.nn as nn
import time
from fft_conv import FFTConv2d

torch.set_num_threads(1)
def compare_convolutions():
	# Set random seed for reproducibility
	torch.manual_seed(42)
	
	# Create input tensor [1, 1, 1000, 1000]
	signal = torch.randn(1, 1, 4000, 4000, dtype=torch.float32)
	
	# Initialize FFTConv2d and Conv2d with same parameters
	fft_conv = FFTConv2d(
		in_channels=1,
		out_channels=16,
		kernel_size=160,
		padding=1,
		stride=1,
		dilation=1,
		groups=1,
		bias=True
	)
	conv = nn.Conv2d(
		in_channels=1,
		out_channels=16,
		kernel_size=160,
		padding=1,
		stride=1,
		dilation=1,
		groups=1,
		bias=True
	)
	
	# Copy weights and bias from fft_conv to conv for fair comparison
	conv.weight.data = fft_conv.weight.data.clone()
	if fft_conv.bias is not None:
		conv.bias.data = fft_conv.bias.data.clone()
	
	# Ensure same device
	if torch.cuda.is_available():
		signal = signal.cuda()
		fft_conv = fft_conv.cuda()
		conv = conv.cuda()
	
	# Warm-up runs to avoid initialization overhead
	fft_conv(signal)
	conv(signal)
	
	# Measure FFTConv2d runtime
	start_time = time.time()
	fft_output = fft_conv(signal)
	fft_time = time.time() - start_time
	
	# Measure Conv2d runtime
	start_time = time.time()
	conv_output = conv(signal)
	conv_time = time.time() - start_time
	
	# Check if outputs are close
	is_close = torch.allclose(fft_output, conv_output, atol=1e-5, rtol=1e-5)
	
	# Print results
	print("FFTConv2d runtime: {:.4f} seconds".format(fft_time))
	print("Conv2d runtime: {:.4f} seconds".format(conv_time))
	print("Outputs are close: {}".format(is_close))
	
	# Print output shapes
	print("FFTConv2d output shape:", fft_output.shape)
	print("Conv2d output shape:", conv_output.shape)
	
	# Compute and print maximum absolute difference
	max_diff = torch.max(torch.abs(fft_output - conv_output))
	print("Maximum absolute difference: {:.6f}".format(max_diff))
	
	return fft_time, conv_time, is_close, max_diff

if __name__ == "__main__":
	fft_time, conv_time, is_close, max_diff = compare_convolutions()
