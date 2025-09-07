# create_fake_dataset.py
import torch
import pickle
import os
from pathlib import Path

def create_fake_dataset(output_dir="tiny_data", num_samples=20, num_classes=3):
    """
    Create a complete fake dataset for DejaVid CPU testing
    """
    # Create directories
    feat_dir = Path(output_dir) / "feats"
    feat_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset parameters (based on paper)
    tse_length = 33  # Time steps
    feature_dim = 1408 + num_classes  # Nf = 1408 + Nc
    
    # Create dictionaries
    id2fname = {}
    id2labels = {}
    id2splits = {}
    
    print(f"Creating {num_samples} fake TSE samples...")
    
    for i in range(num_samples):
        # Create video ID
        vid_id = f"video_{i:04d}"
        
        # Create random TSE: [Time, Features]
        # Using normal distribution similar to real embeddings
        fake_tse = torch.randn(tse_length, feature_dim)
        
        # Save TSE tensor
        filename = f"{vid_id}.pt"
        torch.save(fake_tse, feat_dir / filename)
        
        # Populate dictionaries
        id2fname[vid_id] = filename
        id2labels[vid_id] = i % num_classes  # Assign cyclic classes
        id2splits[vid_id] = 'train' if i < int(num_samples * 0.7) else 'val'  # 70% train, 30% val
    
    # Save dictionaries
    with open(Path(output_dir) / "id2fname.pkl", 'wb') as f:
        pickle.dump(id2fname, f)
    with open(Path(output_dir) / "id2labels.pkl", 'wb') as f:
        pickle.dump(id2labels, f)
    with open(Path(output_dir) / "id2splits.pkl", 'wb') as f:
        pickle.dump(id2splits, f)
    
    # Create dataset info file
    dataset_info = {
        'num_samples': num_samples,
        'num_classes': num_classes,
        'tse_length': tse_length,
        'feature_dim': feature_dim,
        'train_samples': sum(1 for v in id2splits.values() if v == 'train'),
        'val_samples': sum(1 for v in id2splits.values() if v == 'val')
    }
    
    with open(Path(output_dir) / "dataset_info.pkl", 'wb') as f:
        pickle.dump(dataset_info, f)
    
    print(f"Dataset created in {output_dir}/")
    print(f"Train samples: {dataset_info['train_samples']}")
    print(f"Val samples: {dataset_info['val_samples']}")
    print(f"TSE shape: ({tse_length}, {feature_dim})")
    
    return dataset_info

if __name__ == "__main__":
    create_fake_dataset()