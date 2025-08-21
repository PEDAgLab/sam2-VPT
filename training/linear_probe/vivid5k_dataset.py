# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os
import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class ViViD5kDataset(Dataset):
    """
    Dataset class for ViViD-5k dataset.
    
    This dataset loads images and their corresponding segmentation masks
    for training a linear probe on SAM2.
    """
    
    def __init__(
        self,
        annotation_path: str,
        image_dir: str,
        split: str = "train",
        image_size: int = 1024,
        max_objects_per_image: int = 10,
        transform: Optional[transforms.Compose] = None,
    ):
        """
        Initialize the ViViD-5k dataset.
        
        Args:
            annotation_path: Path to the annotation JSON file
            image_dir: Directory containing the images
            split: Dataset split ('train', 'val', 'test')
            image_size: Size to resize images to
            max_objects_per_image: Maximum number of objects to use per image
            transform: Optional transforms to apply
        """
        self.annotation_path = annotation_path
        self.image_dir = image_dir
        self.split = split
        self.image_size = image_size
        self.max_objects_per_image = max_objects_per_image
        
        # Load annotations
        self.annotations = self._load_annotations()
        
        # Filter by split
        self.samples = self._filter_by_split()
        
        # Default transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
            
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_annotations(self) -> Dict:
        """Load annotations from JSON file."""
        with open(self.annotation_path, 'r') as f:
            annotations = json.load(f)
        return annotations
    
    def _filter_by_split(self) -> List[Dict]:
        """Filter samples by split."""
        samples = []
        
        # Create a mapping from image_id to image info
        images = {img['id']: img for img in self.annotations['images']}
        
        # Group annotations by image_id
        annotations_by_image = {}
        for ann in self.annotations['annotations']:
            image_id = ann['image_id']
            if image_id not in annotations_by_image:
                annotations_by_image[image_id] = []
            annotations_by_image[image_id].append(ann)
        
        # Create samples - combine all annotations for each image
        combined_count = 0
        for image_id, image_info in images.items():
            if image_id in annotations_by_image:
                # Combine all segmentations for this image into a single mask
                all_segmentations = []
                num_annotations = len(annotations_by_image[image_id])
                
                for ann in annotations_by_image[image_id]:
                    if isinstance(ann['segmentation'], list):
                        if isinstance(ann['segmentation'][0], list):
                            # Multiple polygons in this annotation
                            all_segmentations.extend(ann['segmentation'])
                        else:
                            # Single polygon in this annotation
                            all_segmentations.append(ann['segmentation'])
                
                # Log if we're combining multiple annotations
                if num_annotations > 1:
                    logger.debug(f"Image {image_id}: combining {num_annotations} annotations into single mask")
                    combined_count += 1
                
                # Use the first annotation for metadata (category_id, bbox, etc.)
                # but combine all segmentations
                first_ann = annotations_by_image[image_id][0]
                
                sample = {
                    'image_id': image_id,
                    'image_path': os.path.join(self.image_dir, image_info['file_name']),
                    'width': image_info['width'],
                    'height': image_info['height'],
                    'segmentation': all_segmentations,  # Combined all segmentations
                    'category_id': first_ann['category_id'],
                    'bbox': first_ann['bbox'],
                    'area': first_ann['area'],
                    'iscrowd': first_ann['iscrowd']
                }
                samples.append(sample)
        
        logger.info(f"Combined multiple annotations for {combined_count} images out of {len(samples)} total images")
        
        # Sort by image_id for consistent splits
        samples.sort(key=lambda x: x['image_id'])
        
        # Create consistent train/val splits based on image_id
        # Use 80% for training, 20% for validation
        total_samples = len(samples)
        train_split_idx = int(0.8 * total_samples)
        
        if self.split == 'train':
            samples = samples[:train_split_idx]
            # Use all training samples (remove limit for full dataset training)
            # samples = samples[:min(len(samples), 1000)]  # Commented out to use full dataset
        elif self.split == 'val':
            samples = samples[train_split_idx:]
            # Use all validation samples (remove limit for full dataset validation)
            # samples = samples[:min(len(samples), 200)]  # Commented out to use full dataset
        elif self.split == 'test':
            # For test, use the same split as val but could be different
            samples = samples[train_split_idx:]
            # samples = samples[:min(len(samples), 200)]  # Commented out to use full dataset
        
        logger.info(f"Split '{self.split}': {len(samples)} samples from total {total_samples}")
        
        return samples
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load image from path."""
        try:
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            # Return a black image as fallback
            return Image.new('RGB', (self.image_size, self.image_size), (0, 0, 0))
    
    def _create_mask_from_segmentation(
        self, 
        segmentation: Union[List, List[List]], 
        width: int, 
        height: int
    ) -> np.ndarray:
        """
        Create binary mask from segmentation polygon.
        
        Args:
            segmentation: Segmentation polygon from COCO format
            width: Image width
            height: Image height
            
        Returns:
            Binary mask as numpy array
        """
        from PIL import Image, ImageDraw
        
        # Create empty mask
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        
        # Handle different segmentation formats
        if isinstance(segmentation, list):
            if isinstance(segmentation[0], list):
                # Multiple polygons
                for polygon in segmentation:
                    if len(polygon) >= 6:  # Need at least 3 points (6 coordinates)
                        draw.polygon(polygon, fill=255)
            else:
                # Single polygon
                if len(segmentation) >= 6:
                    draw.polygon(segmentation, fill=255)
        
        # Convert to numpy array
        mask_array = np.array(mask)
        return mask_array
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample from the dataset."""
        sample = self.samples[idx]
        
        # Load image
        image = self._load_image(sample['image_path'])
        original_size = image.size  # (width, height)
        
        # Create mask
        mask = self._create_mask_from_segmentation(
            sample['segmentation'], 
            sample['width'], 
            sample['height']
        )
        mask = Image.fromarray(mask)
        
        # Apply transforms
        image_tensor = self.transform(image)
        
        # Resize mask to match image size
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_tensor = torch.from_numpy(np.array(mask)).float() / 255.0
        mask_tensor = mask_tensor.unsqueeze(0)  # Add channel dimension
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'image_id': sample['image_id'],
            'original_size': original_size,
        }


def create_vivid5k_dataloader(
    annotation_path: str,
    image_dir: str,
    split: str = "train",
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
    image_size: int = 1024,
    **kwargs
):
    """
    Create a DataLoader for the ViViD-5k dataset.
    
    Args:
        annotation_path: Path to annotation file
        image_dir: Path to image directory
        split: Dataset split
        batch_size: Batch size
        num_workers: Number of workers
        shuffle: Whether to shuffle the dataset
        image_size: Image size
        **kwargs: Additional arguments for dataset
        
    Returns:
        DataLoader instance
    """
    from torch.utils.data import DataLoader
    
    dataset = ViViD5kDataset(
        annotation_path=annotation_path,
        image_dir=image_dir,
        split=split,
        image_size=image_size,
        **kwargs
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=split == 'train'
    )
    
    return dataloader
