#!/usr/bin/env python3
"""
Simple test script to verify the VPT demo functions work correctly.
"""

import os
import sys

# Add the current directory to the path so we can import sam2 modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tests.demo_segmentation import run_sam_vpt_disabled, run_sam_vpt_enabled


def test_vpt_functions():
    """Test that both VPT functions work correctly."""
    print("🧪 Testing VPT Demo Functions")
    print("=" * 50)
    
    # Configuration
    image_path = "notebooks/images/cars.jpg"
    checkpoint_path = "checkpoints/sam2.1_hiera_base_plus.pt"
    
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return False
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    # Test VPT disabled function
    print("\n1️⃣ Testing VPT Disabled Function...")
    try:
        masks_disabled, scores_disabled, coords_disabled, labels_disabled = run_sam_vpt_disabled(image_path, checkpoint_path)
        
        if masks_disabled is not None:
            print(f"✅ VPT Disabled: Generated {len(masks_disabled)} masks")
            print(f"   Best score: {max(scores_disabled):.3f}")
        else:
            print("❌ VPT Disabled function failed")
            return False
    except Exception as e:
        print(f"❌ Error in VPT disabled function: {e}")
        return False
    
    # Test VPT enabled function
    print("\n2️⃣ Testing VPT Enabled Function...")
    try:
        masks_enabled, scores_enabled, coords_enabled, labels_enabled = run_sam_vpt_enabled(image_path, checkpoint_path)
        
        if masks_enabled is not None:
            print(f"✅ VPT Enabled: Generated {len(masks_enabled)} masks")
            print(f"   Best score: {max(scores_enabled):.3f}")
        else:
            print("❌ VPT Enabled function failed")
            return False
    except Exception as e:
        print(f"❌ Error in VPT enabled function: {e}")
        return False
    
    # Compare results
    print("\n📊 Results Comparison:")
    print("-" * 30)
    print(f"VPT Disabled - Best score: {max(scores_disabled):.3f}")
    print(f"VPT Enabled  - Best score: {max(scores_enabled):.3f}")
    print(f"Score difference: {max(scores_enabled) - max(scores_disabled):.3f}")
    
    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    test_vpt_functions()
