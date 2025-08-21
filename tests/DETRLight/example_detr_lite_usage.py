#!/usr/bin/env python3
"""
Example usage of DETRLitePromptHead with Hungarian matching
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.modeling import DETRLitePromptHead


def hungarian_matching(pred_boxes, pred_scores, gt_boxes, gt_scores):
    """
    Simple Hungarian matching implementation for demonstration.
    In practice, you might want to use a more sophisticated implementation.
    
    Args:
        pred_boxes: (B, K, 4) predicted boxes
        pred_scores: (B, K) predicted objectness scores
        gt_boxes: (B, N, 4) ground truth boxes
        gt_scores: (B, N) ground truth objectness scores
        
    Returns:
        matched_indices: List of (pred_idx, gt_idx) pairs for each batch
    """
    # This is a simplified version - in practice you'd use scipy.optimize.linear_sum_assignment
    # or implement a proper Hungarian algorithm
    B, K, _ = pred_boxes.shape
    matched_indices = []
    
    for b in range(B):
        # Simple greedy matching for demonstration
        # In practice, use proper Hungarian algorithm with cost matrix
        pred_boxes_b = pred_boxes[b]  # (K, 4)
        gt_boxes_b = gt_boxes[b]      # (N, 4)
        
        # Calculate IoU between all pairs
        K_boxes, N_boxes = pred_boxes_b.shape[0], gt_boxes_b.shape[0]
        ious = torch.zeros(K_boxes, N_boxes)
        
        for i in range(K_boxes):
            for j in range(N_boxes):
                # Simple IoU calculation (assuming boxes are in [0,1] format)
                box1, box2 = pred_boxes_b[i], gt_boxes_b[j]
                x1 = max(box1[0], box2[0])
                y1 = max(box1[1], box2[1])
                x2 = min(box1[0] + box1[2], box2[0] + box2[2])
                y2 = min(box1[1] + box1[3], box2[1] + box2[3])
                
                if x2 > x1 and y2 > y1:
                    intersection = (x2 - x1) * (y2 - y1)
                    area1 = box1[2] * box1[3]
                    area2 = box2[2] * box2[3]
                    union = area1 + area2 - intersection
                    ious[i, j] = intersection / union if union > 0 else 0
        
        # Greedy matching (for demonstration - use proper Hungarian in practice)
        matched = []
        used_gt = set()
        for pred_idx in range(K_boxes):
            best_gt = -1
            best_iou = 0
            for gt_idx in range(N_boxes):
                if gt_idx not in used_gt and ious[pred_idx, gt_idx] > best_iou:
                    best_iou = ious[pred_idx, gt_idx]
                    best_gt = gt_idx
            
            if best_gt >= 0 and best_iou > 0.5:  # IoU threshold
                matched.append((pred_idx, best_gt))
                used_gt.add(best_gt)
        
        matched_indices.append(matched)
    
    return matched_indices


def compute_detr_loss(pred_boxes, pred_scores, pred_prompts, gt_boxes, gt_scores, gt_prompts):
    """
    Compute DETR-style loss with Hungarian matching.
    
    Args:
        pred_boxes: (B, K, 4) predicted boxes
        pred_scores: (B, K) predicted objectness scores
        pred_prompts: (B, K, T, 256) predicted prompt embeddings
        gt_boxes: (B, N, 4) ground truth boxes
        gt_scores: (B, N) ground truth objectness scores
        gt_prompts: (B, N, T, 256) ground truth prompt embeddings
        
    Returns:
        total_loss: Combined loss
    """
    # Hungarian matching
    matched_indices = hungarian_matching(pred_boxes, pred_scores, gt_boxes, gt_scores)
    
    total_loss = 0
    num_matches = 0
    
    for b, matches in enumerate(matched_indices):
        for pred_idx, gt_idx in matches:
            # Box loss (L1 + IoU)
            box_loss = F.l1_loss(pred_boxes[b, pred_idx], gt_boxes[b, gt_idx])
            total_loss += box_loss
            
            # Objectness loss (binary cross entropy)
            obj_loss = F.binary_cross_entropy_with_logits(
                pred_scores[b, pred_idx], gt_scores[b, gt_idx]
            )
            total_loss += obj_loss
            
            # Prompt embedding loss (L2)
            prompt_loss = F.mse_loss(pred_prompts[b, pred_idx], gt_prompts[b, gt_idx])
            total_loss += prompt_loss
            
            num_matches += 1
    
    # Add classification loss for unmatched predictions (background)
    for b in range(pred_scores.shape[0]):
        matched_preds = {idx for idx, _ in matched_indices[b]}
        for pred_idx in range(pred_scores.shape[1]):
            if pred_idx not in matched_preds:
                # This prediction should be background (score = 0)
                bg_loss = F.binary_cross_entropy_with_logits(
                    pred_scores[b, pred_idx], torch.tensor(0.0, device=pred_scores.device)
                )
                total_loss += bg_loss
    
    return total_loss / max(num_matches, 1)


def example_training_loop():
    """Example training loop with DETRLitePromptHead."""
    
    # Create the head
    head = DETRLitePromptHead(
        d_model=256,
        num_queries=100,
        num_decoder_layers=6,
        num_prompt_tokens=1,
        aux_loss=True,
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4)
    
    # Training loop
    for epoch in range(10):
        # Simulate batch of data
        batch_size = 2
        feats_64 = torch.randn(batch_size, 256, 64, 64)
        
        # Simulate ground truth (in practice, this would come from your dataset)
        num_gt_objects = torch.randint(1, 5, (batch_size,))
        max_gt = max(num_gt_objects)
        
        gt_boxes = torch.rand(batch_size, max_gt, 4)  # (cx, cy, w, h) in [0,1]
        gt_scores = torch.ones(batch_size, max_gt)  # All objects have score 1
        gt_prompts = torch.randn(batch_size, max_gt, 1, 256)  # Prompt embeddings
        
        # Forward pass
        outputs = head(feats_64)
        
        # Use final layer predictions for loss computation
        if outputs["aux"] is not None:
            # Use auxiliary outputs (list format) - get the last layer
            pred_scores = outputs["aux"][-1]["scores"]
            pred_boxes = outputs["aux"][-1]["boxes"]
            pred_prompts = outputs["aux"][-1]["prompts"]
        else:
            # Use main outputs (tensor format)
            pred_scores = outputs["scores"]
            pred_boxes = outputs["boxes"] 
            pred_prompts = outputs["prompts"]
        
        # Compute loss
        loss = compute_detr_loss(
            pred_boxes, pred_scores, pred_prompts,
            gt_boxes, gt_scores, gt_prompts
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 2 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    print("Training example completed!")


if __name__ == "__main__":
    print("Running DETRLitePromptHead training example...")
    example_training_loop()
