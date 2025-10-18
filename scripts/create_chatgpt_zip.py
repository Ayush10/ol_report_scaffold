#!/usr/bin/env python3
"""
Create ChatGPT Zip File

This script creates a zip file containing all the necessary code files
for ChatGPT analysis, excluding datasets, results, and virtual environment.

Usage:
    python scripts/create_chatgpt_zip.py

The zip file will be created as 'chatgpt_codebase.zip' in the project root.
"""

import os
import zipfile
from pathlib import Path

def should_include_file(file_path, include_patterns, exclude_patterns):
    """Check if a file should be included based on patterns"""
    file_str = str(file_path)
    
    # Check exclude patterns first
    for pattern in exclude_patterns:
        if pattern in file_str:
            return False
    
    # Check include patterns
    for pattern in include_patterns:
        if pattern in file_str:
            return True
    
    return False

def create_chatgpt_zip():
    """Create zip file with code for ChatGPT analysis"""
    
    # Define what to include and exclude
    include_patterns = [
        # Core source code
        'src/',
        'scripts/',
        'configs/',
        # Documentation and requirements
        'README.md',
        'requirements.txt',
        'DOCSTRING_template.md',
        # Data splits (small metadata files)
        'data/splits/',
    ]
    
    exclude_patterns = [
        # Exclude large datasets
        'data/raw/',
        # Exclude results
        'results/',
        # Exclude virtual environment
        'olreport/',
        # Exclude cache files
        '__pycache__/',
        '.pyc',
        '.pyo',
        # Exclude system files
        '.DS_Store',
        '.git/',
        '.gitignore',
    ]
    
    project_root = Path.cwd()
    zip_path = project_root / "chatgpt_codebase.zip"
    
    print("📦 Creating ChatGPT zip file...")
    print(f"📁 Project root: {project_root}")
    print(f"💾 Output file: {zip_path}")
    print()
    
    # Remove existing zip if it exists
    if zip_path.exists():
        zip_path.unlink()
        print("🗑️  Removed existing zip file")
    
    included_files = []
    excluded_files = []
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Walk through all files in the project
        for root, dirs, files in os.walk(project_root):
            root_path = Path(root)
            
            # Skip certain directories entirely
            if any(pattern in str(root_path) for pattern in ['olreport/', 'results/', '__pycache__/', '.git/']):
                continue
            
            for file in files:
                file_path = root_path / file
                rel_path = file_path.relative_to(project_root)
                
                if should_include_file(rel_path, include_patterns, exclude_patterns):
                    # Add file to zip
                    zipf.write(file_path, rel_path)
                    included_files.append(str(rel_path))
                else:
                    excluded_files.append(str(rel_path))
    
    print("✅ Zip file created successfully!")
    print()
    print("📋 INCLUDED FILES:")
    print("=" * 60)
    for file in sorted(included_files):
        print(f"  ✓ {file}")
    
    print()
    print("🚫 EXCLUDED FILES:")
    print("=" * 60)
    for file in sorted(excluded_files):
        print(f"  ✗ {file}")
    
    print()
    print(f"📊 SUMMARY:")
    print(f"  • Total files included: {len(included_files)}")
    print(f"  • Total files excluded: {len(excluded_files)}")
    print(f"  • Zip file size: {zip_path.stat().st_size / (1024*1024):.2f} MB")
    print()
    print("🤖 Ready to upload to ChatGPT!")
    print(f"📁 File: {zip_path}")

def print_file_structure():
    """Print the structure of what will be included"""
    print("📁 ZIP FILE STRUCTURE:")
    print("=" * 60)
    print("""
chatgpt_codebase.zip
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── DOCSTRING_template.md              # Documentation template
├── configs/                           # Configuration files
│   ├── accidents_severity.yaml       # Accidents dataset config
│   └── hotel_classification.yaml     # Hotel dataset config
├── data/splits/                       # Data split metadata (small files)
│   ├── accidents_splits.json         # Train/val/test splits for accidents
│   └── hotel_splits.json             # Train/val/test splits for hotel
├── scripts/                          # All Python scripts
│   ├── prepare_splits.py             # Data preparation
│   ├── run_part1_ro.py               # Part 1: Random Optimization
│   ├── run_part2_ablate.py           # Part 2: Ablation Studies
│   ├── run_part3_regularization.py   # Part 3: Regularization
│   ├── run_part4_integrated.py       # Part 4: Integrated Approach
│   ├── sample_us_accidents_one_million.py  # Data sampling
│   ├── system_info.py                # System information gathering
│   ├── time_probe_all_parts.py       # Timing analysis
│   └── time_probe_part34.py          # Parts 3&4 timing
└── src/olreport/                     # Core source code
    ├── __init__.py                   # Package initialization
    ├── data/                         # Data handling
    │   ├── loaders.py                # Dataset loaders
    │   └── transforms.py             # Data transformations
    ├── models/                       # Model definitions
    │   ├── factory.py                # Model factory
    │   └── mlp_tabular.py            # MLP implementation
    ├── optim/                        # Optimizers
    │   └── adam_nobias.py            # Custom Adam optimizer
    ├── ro/                           # Random Optimization
    │   ├── algorithms.py             # RO algorithms
    │   └── objective.py              # Objective functions
    ├── trainers/                     # Training logic
    │   ├── ablation.py               # Ablation studies
    │   └── regularization.py        # Regularization experiments
    └── utils/                        # Utilities
        ├── device.py                 # Device management
        ├── eval_counts.py            # Evaluation counting
        ├── metrics.py                # Metrics calculation
        └── seed.py                   # Random seed management
""")

if __name__ == "__main__":
    print_file_structure()
    print()
    create_chatgpt_zip()
