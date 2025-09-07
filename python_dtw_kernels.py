# python_dtw_kernels.py - Debug version
import torch
import numpy as np

def run_dtw_kernel(k_feat_slope, k_feat_intercept, feat_batch_size, *runner_args):
    """Debug version to see actual argument order"""
    print(f"Runner called with {len(runner_args)} runner_args")
    print(f"Types: {[type(arg).__name__ for arg in runner_args]}")
    
    for i, arg in enumerate(runner_args):
        if hasattr(arg, 'shape'):
            print(f"runner_args[{i}]: {type(arg).__name__} shape {arg.shape}")
        else:
            print(f"runner_args[{i}]: {type(arg).__name__} = {arg}")
    
    # Let's try to figure out the order by checking types
    k_feats = None
    k_feat_weights = None
    multi_s_feats = None
    
    for i, arg in enumerate(runner_args):
        if hasattr(arg, 'shape') and len(arg.shape) == 2:  # Probably k_feats or k_feat_weights
            if k_feats is None:
                k_feats = arg
                print(f"Assuming runner_args[{i}] is k_feats")
            else:
                k_feat_weights = arg
                print(f"Assuming runner_args[{i}] is k_feat_weights")
        elif isinstance(arg, list) and len(arg) > 0 and hasattr(arg[0], 'shape'):
            multi_s_feats = arg
            print(f"Assuming runner_args[{i}] is multi_s_feats")
    
    if k_feats is not None:
        print(f"k_feats shape: {k_feats.shape}")
    if k_feat_weights is not None:
        print(f"k_feat_weights shape: {k_feat_weights.shape}")
    if multi_s_feats is not None:
        print(f"multi_s_feats length: {len(multi_s_feats)}, first element shape: {multi_s_feats[0].shape}")

# Create real implementation modules
class RealDTWModule:
    run = run_dtw_kernel

# Replace mock modules with real ones
dtw_kernel = RealDTWModule()
dtw_kernel_mm = RealDTWModule()
dtw_kernel_fp = RealDTWModule()
dtw_kernel_mm_fp = RealDTWModule()
dtw_kernel_dba = RealDTWModule()
dtw_kernel_mm_dba = RealDTWModule()