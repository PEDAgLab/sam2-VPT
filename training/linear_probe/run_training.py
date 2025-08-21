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

from training.linear_probe.train_linear_probe import LinearProbeTrainer


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('linear_probe_training.log')
        ]
    )


def main():
    """Main function to run linear probe training."""
    parser = argparse.ArgumentParser(description="Run SAM2 Linear Probe Training")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/linear_probe_vivid5k.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--vpt-checkpoint", 
        type=str, 
        default=None,
        help="Path to VPT weights checkpoint to load"
    )
    parser.add_argument(
        "--gpu", 
        type=int, 
        default=0,
        help="GPU device ID to use"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Set GPU device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    
    try:
        logger.info("🚀 Starting SAM2 Linear Probe Training")
        logger.info(f"📁 Config file: {args.config}")
        logger.info(f"🖥️  GPU device: {args.gpu}")
        
        if args.checkpoint:
            logger.info(f"📂 Resuming from checkpoint: {args.checkpoint}")
        
        if args.vpt_checkpoint:
            logger.info(f"🔧 Loading VPT weights from: {args.vpt_checkpoint}")
        
        # Create trainer and start training
        trainer = LinearProbeTrainer(args.config)
        
        if args.vpt_checkpoint:
            trainer.load_vpt_weights(args.vpt_checkpoint)
        
        if args.checkpoint:
            trainer.load_checkpoint(args.checkpoint)
        
        trainer.train()
        
        logger.info("✅ Training completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("⏹️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Training failed with error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
