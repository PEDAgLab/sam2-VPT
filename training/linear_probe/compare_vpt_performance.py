#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import logging
import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from omegaconf import OmegaConf


def compare_configs():
    """Compare head-only vs VPT training configurations."""
    print("📊 Comparing Head-only vs VPT Training Configurations")
    print("=" * 60)
    
    configs = {
        "Head-only": "configs/linear_probe_vivid5k.yaml",
        "VPT Training": "configs/linear_probe_vivid5k_vpt.yaml"
    }
    
    for name, config_path in configs.items():
        if os.path.exists(config_path):
            config = OmegaConf.load(config_path)
            print(f"\n🔧 {name} Configuration:")
            print(f"   VPT Enabled: {config.model.vpt_enabled}")
            print(f"   Train VPT: {config.model.get('train_vpt', False)}")
            print(f"   VPT LR Multiplier: {config.model.get('vpt_lr_multiplier', 'N/A')}")
            print(f"   Save VPT Separately: {config.training.get('save_vpt_separately', False)}")
            print(f"   VPT Checkpoint Dir: {config.training.get('vpt_checkpoint_dir', 'N/A')}")
        else:
            print(f"\n❌ {name} config not found: {config_path}")


def show_training_commands():
    """Show training commands for both modes."""
    print("\n🚀 Training Commands")
    print("=" * 60)
    
    print("\n📈 Head-only Training (Baseline):")
    print("   python training/linear_probe/run_training.py \\")
    print("       --config configs/linear_probe_vivid5k.yaml \\")
    print("       --gpu 0")
    
    print("\n🎯 VPT Training (Experimental):")
    print("   python training/linear_probe/run_training.py \\")
    print("       --config configs/linear_probe_vivid5k_vpt.yaml \\")
    print("       --gpu 0")
    
    print("\n📊 Resume VPT Training:")
    print("   python training/linear_probe/run_training.py \\")
    print("       --config configs/linear_probe_vivid5k_vpt.yaml \\")
    print("       --gpu 0 \\")
    print("       --vpt-checkpoint checkpoints/vpt/best_vpt_weights.pth")


def show_expected_performance():
    """Show expected performance characteristics."""
    print("\n📈 Expected Performance Characteristics")
    print("=" * 60)
    
    print("\n🔧 Head-only Training:")
    print("   ✅ Fast training (~1K parameters)")
    print("   ✅ Low memory usage")
    print("   ✅ Simple optimization")
    print("   ⚠️  Limited adaptation capability")
    print("   ⚠️  May not reach full potential")
    
    print("\n🎯 VPT Training:")
    print("   ✅ Better adaptation (~11M parameters)")
    print("   ✅ Task-specific representations")
    print("   ✅ Modular weight saving")
    print("   ⚠️  Slower training")
    print("   ⚠️  Higher memory usage")
    print("   ⚠️  More complex optimization")


def show_checkpoint_structure():
    """Show checkpoint structure for both modes."""
    print("\n💾 Checkpoint Structure")
    print("=" * 60)
    
    print("\n📁 Head-only Training:")
    print("   checkpoints/linear_probe/")
    print("   ├── checkpoint_epoch_X.pth")
    print("   ├── best_checkpoint.pth")
    print("   └── (contains: head weights, optimizer, scheduler)")
    
    print("\n📁 VPT Training:")
    print("   checkpoints/linear_probe/")
    print("   ├── checkpoint_epoch_X.pth")
    print("   ├── best_checkpoint.pth")
    print("   └── (contains: head weights, optimizer, scheduler)")
    print("   ")
    print("   checkpoints/vpt/")
    print("   ├── vpt_weights_epoch_X.pth")
    print("   ├── best_vpt_weights.pth")
    print("   └── (contains: VPT parameters, metadata)")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Compare VPT vs Head-only Training")
    parser.add_argument(
        "--compare-configs", 
        action="store_true",
        help="Compare configuration differences"
    )
    parser.add_argument(
        "--show-commands", 
        action="store_true",
        help="Show training commands"
    )
    parser.add_argument(
        "--show-performance", 
        action="store_true",
        help="Show expected performance characteristics"
    )
    parser.add_argument(
        "--show-checkpoints", 
        action="store_true",
        help="Show checkpoint structure"
    )
    parser.add_argument(
        "--all", 
        action="store_true",
        help="Show all comparisons"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    if args.all or not any([args.compare_configs, args.show_commands, args.show_performance, args.show_checkpoints]):
        # Show all by default
        compare_configs()
        show_training_commands()
        show_expected_performance()
        show_checkpoint_structure()
    else:
        if args.compare_configs:
            compare_configs()
        if args.show_commands:
            show_training_commands()
        if args.show_performance:
            show_expected_performance()
        if args.show_checkpoints:
            show_checkpoint_structure()
    
    print("\n" + "=" * 60)
    print("🎯 Recommendation:")
    print("   1. Start with head-only training to establish baseline")
    print("   2. Run VPT training to see if it improves performance")
    print("   3. Compare validation metrics between the two approaches")
    print("   4. Use the better performing approach for your use case")


if __name__ == "__main__":
    main()
