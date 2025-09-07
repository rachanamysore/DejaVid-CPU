# utils.py - CPU version with Python DTW implementations
from commons import *

# Replace CUDA imports with Python implementations
try:
    # Try to import our Python implementations
    from python_dtw_kernels import (
        dtw_kernel, dtw_kernel_mm, dtw_kernel_dba, dtw_kernel_mm_dba,
        dtw_kernel_fp, dtw_kernel_mm_fp
    )
    print("Using Python DTW implementations (CPU mode)")
except ImportError:
    # Fallback: create mock modules
    print("Warning: Using mock DTW implementations")
    
    class MockDTWModule:
        def run(self, *args, **kwargs):
            print("DTW kernel called (mock implementation)")
            return torch.zeros(1), torch.zeros(1)
    
    dtw_kernel = MockDTWModule()
    dtw_kernel_mm = MockDTWModule()
    dtw_kernel_dba = MockDTWModule()
    dtw_kernel_mm_dba = MockDTWModule()
    dtw_kernel_fp = MockDTWModule()
    dtw_kernel_mm_fp = MockDTWModule()

def _call_dtw_runner(k_feats, k_feat_weights, multi_s_feats, runner, use_fixed_path, feat_batch_size=128):
    if not use_fixed_path:
        args = [k_feats.contiguous(), k_feat_weights.contiguous(), [s.contiguous() for s in multi_s_feats]]
    else:
        args = [k_feats[0].contiguous(), k_feat_weights[0].contiguous(), k_feats[1].contiguous(), k_feat_weights[1].contiguous(), [s.contiguous() for s in multi_s_feats]]

    args.append([sample.shape[0] for sample in multi_s_feats])
    args.extend(args[0].shape)
    args.append(len(multi_s_feats))
    # Handle case where args[-4] might be a list
    dim4 = args[-4][0] if isinstance(args[-4], list) else args[-4]
    k_feat_slope, k_feat_intercept = \
    torch.zeros((args[-1], dim4, args[-3], args[-2]), device=args[0].device), \
    torch.zeros((args[-1], dim4, args[-3], args[-2]), device=args[0].device)
    
    # Call the appropriate runner (handle both functions and bound methods)
    if hasattr(runner, '__self__'):  # It's a bound method
        runner(k_feat_slope, k_feat_intercept, feat_batch_size, *args)
    else:  # It's a function
        runner(*args, k_feat_slope, k_feat_intercept, feat_batch_size)
    return k_feat_slope, k_feat_intercept

def call_dtw_kernel(k_feats, k_feat_weights, multi_s_feats, use_mm, use_fixed_path, feat_batch_size=128):
    return _call_dtw_runner(k_feats, k_feat_weights, multi_s_feats, 
                          (dtw_kernel_mm.run if not use_fixed_path else dtw_kernel_mm_fp.run) if use_mm else 
                          (dtw_kernel.run if not use_fixed_path else dtw_kernel_fp.run), 
                          use_fixed_path, feat_batch_size)

def call_dtw_kernel_dba(k_feats, k_feat_weights, multi_s_feats, use_mm, feat_batch_size=128):
    return _call_dtw_runner(k_feats, k_feat_weights, multi_s_feats, 
                          dtw_kernel_mm_dba.run if use_mm else dtw_kernel_dba.run, 
                          False, feat_batch_size)