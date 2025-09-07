# DejaVid CPU Version

CPU-only implementation of DejaVid: Encoder-Agnostic Learned Temporal Matching for Video Classification.

## Reference

If you find this work useful, please consider citing the original paper:

```bibtex
@inproceedings{ho2025dejavid,
  title={DejaVid: Encoder-Agnostic Learned Temporal Matching for Video Classification},
  author={Ho, Darryl and Madden, Samuel},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={24023--24032},
  year={2025}
}
```

**Original Repository**: [https://github.com/darrylho/DejaVid](https://github.com/darrylho/DejaVid)

## 🚀 Features

- Complete CPU conversion (no CUDA dependencies)
- Real DTW algorithm implementation in Python  
- Small config ready for testing
- Works on any machine with PyTorch
- Maintains original algorithm functionality

## Requirements

- Python 3.8+
- PyTorch (CPU version)
- NumPy
- tqdm

## Quick Start

1. **Create fake dataset** (for testing):
```bash
python create_fake_dataset.py
```

2. **Run small config training**:
```bash
python run_training.py
```

## Project Structure

```
├── commons.py             # Common utilities
├── datasets.py            # Dataset loading
├── dba.py                 # DTW Barycenter Averaging
├── dtw_model_dist.py      # Main DTW model (CPU version)
├── engine_dist.py         # Training engine
├── main_dist.py           # Main training script
├── utils.py               # Utility functions
├── python_dtw_kernels.py  # Python DTW implementation
├── run_training.py        # Small config runner
├── create_fake_dataset.py # Dataset generator
└── tiny_data/             # Example dataset
```

## CPU Conversion Details

This version removes all CUDA dependencies including:
- Removed `.cuda()` calls and GPU device placement
- Removed distributed training (DDP) code
- Replaced CUDA kernels with Python DTW implementations
- Removed multiprocessing for CPU compatibility

## License

This project maintains the same license as the original DejaVid repository.
