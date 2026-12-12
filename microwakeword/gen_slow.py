import sys
sys.path.insert(0, "../vendor/piper-sample-generator")
from generate_samples import generate_samples
generate_samples("computer please help me", "generated_slow", max_samples=8000, batch_size=100, slerp_weights=[0.25, 0.5, 0.75], noise_scale_ws=[0.6, 0.8, 1.0], length_scales=[1.5, 1.75, 2.0])
