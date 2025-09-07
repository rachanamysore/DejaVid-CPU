# run_training.py - Run main training with small config
import torch
import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_dist import main

def run_small_config():
    """Run training with small configuration"""
    # Create a proper args object with all required attributes
    class Args:
        def __init__(self):
            # Set all required attributes
            self.num_kernel_workers = None
            self.feat_batch_size = 32
            self.sample_size_per_class = 5
            self.max_iter = 10
            self.num_classes = 3
            self.num_timesteps = 8
            self.num_feats_per_timestep = 1411
            self.num_epochs = 2
            self.lr = 0.001
            self.batch_size = 2
            self.seed = 42
            self.shared_dir = ""
            self.prefetch_factor = 2
            self.dataset = "K400DatasetDist"
            
            self.id2splits_pkl_path = 'tiny_data/id2splits.pkl'
            self.id2labels_pkl_path = 'tiny_data/id2labels.pkl'
            self.id2fname_pkl_path = 'tiny_data/id2fname.pkl'
            self.id2feats_pkl_path_root = 'tiny_data/feats'
            self.mean_series_cached_filename_prefix = 'tiny_centroids'
            
            self.use_mm = 0
            self.first_order_penalty = 0
            self.second_order_penalty = 0
            self.load_weights_path = None
            self.validation = 0
            self.use_fixed_path = 0
            self.ms_lr_div = 3
            self.w_one_init = 0
            self.save_model = 0
            self.warmup_epochs = 0
            self.b1_flw = 0.9
            self.b2_flw = 0.999
            self.b1_ms = 0.9
            self.b2_ms = 0.999
            self.lmr = 1
            self.output_pred_label_prefix = None
    
    # Create an instance of Args
    args = Args()
    print("Starting training with small config...")
    main(args)

if __name__ == "__main__":
    run_small_config()