#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from training.linear_probe.vivid5k_dataset import ViViD5kDataset


def test_splits():
    """Test that train and val splits use different data."""
    print("🧪 Testing Train/Val Splits")
    print("=" * 50)
    
    # Check if annotation file exists
    annotation_path = "/media/jonathan/datadisk1/vivid-5k/ViViD-5k/data/anns/instances_updated_fixed_clean_robust_no_corrupted.json"
    image_dir = "/media/jonathan/datadisk1/vivid-5k/ViViD-5k/data/images/"
    
    if not os.path.exists(annotation_path):
        print(f"❌ Annotation file not found: {annotation_path}")
        return False
    
    if not os.path.exists(image_dir):
        print(f"❌ Image directory not found: {image_dir}")
        return False
    
    try:
        # Create train and val datasets
        train_dataset = ViViD5kDataset(
            annotation_path=annotation_path,
            image_dir=image_dir,
            split="train",
            image_size=1024,
            max_objects_per_image=10,
        )
        
        val_dataset = ViViD5kDataset(
            annotation_path=annotation_path,
            image_dir=image_dir,
            split="val",
            image_size=1024,
            max_objects_per_image=10,
        )
        
        print(f"✅ Datasets created successfully!")
        print(f"   Train dataset size: {len(train_dataset)}")
        print(f"   Val dataset size: {len(val_dataset)}")
        
        # Get image IDs from both datasets
        train_image_ids = set()
        val_image_ids = set()
        
        for i in range(min(10, len(train_dataset))):
            sample = train_dataset[i]
            train_image_ids.add(sample['image_id'])
        
        for i in range(min(10, len(val_dataset))):
            sample = val_dataset[i]
            val_image_ids.add(sample['image_id'])
        
        print(f"\n📊 Sample Image IDs:")
        print(f"   Train IDs (first 10): {sorted(list(train_image_ids))}")
        print(f"   Val IDs (first 10): {sorted(list(val_image_ids))}")
        
        # Check for overlap
        overlap = train_image_ids.intersection(val_image_ids)
        
        if len(overlap) == 0:
            print(f"✅ No overlap between train and val splits!")
            print(f"   This confirms they use different data.")
        else:
            print(f"❌ Found overlap between train and val splits!")
            print(f"   Overlapping IDs: {overlap}")
            return False
        
        # Test that the splits are consistent
        print(f"\n🔄 Testing split consistency...")
        
        # Create datasets again to test consistency
        train_dataset2 = ViViD5kDataset(
            annotation_path=annotation_path,
            image_dir=image_dir,
            split="train",
            image_size=1024,
            max_objects_per_image=10,
        )
        
        val_dataset2 = ViViD5kDataset(
            annotation_path=annotation_path,
            image_dir=image_dir,
            split="val",
            image_size=1024,
            max_objects_per_image=10,
        )
        
        # Check that sizes are consistent
        if len(train_dataset) == len(train_dataset2) and len(val_dataset) == len(val_dataset2):
            print(f"✅ Split sizes are consistent across multiple dataset creations")
        else:
            print(f"❌ Split sizes are inconsistent!")
            return False
        
        # Check that first few samples are the same (deterministic)
        train_consistent = True
        val_consistent = True
        
        for i in range(min(5, len(train_dataset))):
            if train_dataset[i]['image_id'] != train_dataset2[i]['image_id']:
                train_consistent = False
                break
        
        for i in range(min(5, len(val_dataset))):
            if val_dataset[i]['image_id'] != val_dataset2[i]['image_id']:
                val_consistent = False
                break
        
        if train_consistent and val_consistent:
            print(f"✅ Splits are deterministic (same samples on multiple runs)")
        else:
            print(f"❌ Splits are not deterministic!")
            return False
        
        print(f"\n🎉 All split tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        print(traceback.format_exc())
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    success = test_splits()
    sys.exit(0 if success else 1)
