# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest
import torch
import torch.nn as nn
import tempfile
import os
from typing import List, Tuple

from sam2.modeling.backbones.hieradet import Hiera
from sam2.modeling.backbones.hiera_vpt import HieraVPT
from sam2.modeling.backbones.vpt_wrappers import MultiScaleAttentionVPTWrapper, MultiScaleBlockVPTWrapper
from sam2.modeling.backbones.vpt_utils import (
    initialize_prompts,
    validate_vpt_compatibility,
    count_vpt_parameters,
    create_vpt_optimizer,
    verify_gradient_flow,
    format_vpt_info,
    estimate_memory_overhead
)


class TestHieraVPTBase(unittest.TestCase):
    """Test base Hiera functionality with VPT disabled."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create a small Hiera model for testing
        self.hiera_config = {
            'embed_dim': 96,
            'num_heads': 1,
            'stages': (2, 3, 4, 2),  # Smaller for faster testing
            'return_interm_layers': True,
        }
        
        # Create base Hiera model
        self.base_hiera = Hiera(**self.hiera_config)
        
        # Create HieraVPT model with VPT disabled
        self.hiera_vpt_disabled = HieraVPT(
            **self.hiera_config,
            vpt_enabled=False
        )
        
        # Test input
        self.batch_size = 2
        self.input_shape = (self.batch_size, 3, 1024, 1024)
        self.test_input = torch.randn(*self.input_shape, device=self.device)
    
    def test_base_hiera_functionality(self):
        """Test that base Hiera model works correctly."""
        self.base_hiera.to(self.device)
        self.base_hiera.eval()
        
        with torch.no_grad():
            outputs = self.base_hiera(self.test_input)
        
        # Check outputs
        self.assertIsInstance(outputs, list)
        self.assertGreater(len(outputs), 0)
        
        # Check output shapes (should be [B, C, H, W] format)
        for i, output in enumerate(outputs):
            self.assertEqual(output.shape[0], self.batch_size)  # Batch size
            self.assertEqual(output.shape[1], output.shape[1])  # Channels
            self.assertGreater(output.shape[2], 0)  # Height
            self.assertGreater(output.shape[3], 0)  # Width
    
    def test_hiera_vpt_disabled_identical_to_base(self):
        """Test that HieraVPT with VPT disabled behaves identically to base Hiera."""
        # Set random seed for reproducible results
        torch.manual_seed(42)
        
        # Create models with same seed
        base_model = Hiera(**self.hiera_config)
        torch.manual_seed(42)
        vpt_model = HieraVPT(**self.hiera_config, vpt_enabled=False)
        
        base_model.to(self.device)
        vpt_model.to(self.device)
        
        base_model.eval()
        vpt_model.eval()
        
        with torch.no_grad():
            base_outputs = base_model(self.test_input)
            vpt_outputs = vpt_model(self.test_input)
        
        # Check that outputs are identical
        self.assertEqual(len(base_outputs), len(vpt_outputs))
        
        for base_out, vpt_out in zip(base_outputs, vpt_outputs):
            torch.testing.assert_close(base_out, vpt_out, atol=1e-6, rtol=1e-6)
    
    def test_vpt_disabled_state(self):
        """Test that VPT is properly disabled by default."""
        self.assertFalse(self.hiera_vpt_disabled.vpt_enabled)
        self.assertEqual(self.hiera_vpt_disabled.vpt_num_tokens, 0)
        
        # Check that no VPT parameters exist
        vpt_params = list(self.hiera_vpt_disabled.vpt_parameters())
        self.assertEqual(len(vpt_params), 0)
        
        # Check VPT info
        vpt_info = self.hiera_vpt_disabled.get_vpt_info()
        self.assertFalse(vpt_info['enabled'])


class TestVPTWrappers(unittest.TestCase):
    """Test VPT wrapper classes."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create a small attention module for testing
        from sam2.modeling.backbones.hieradet import MultiScaleAttention, MultiScaleBlock
        
        self.attention = MultiScaleAttention(
            dim=96,
            dim_out=96,
            num_heads=1
        )
        
        self.block = MultiScaleBlock(
            dim=96,
            dim_out=96,
            num_heads=1
        )
        
        # Test input
        self.batch_size = 2
        self.input_shape = (self.batch_size, 16, 16, 96)  # Smaller for testing
        self.test_input = torch.randn(*self.input_shape, device=self.device)
    
    def test_attention_wrapper_creation(self):
        """Test creation of attention wrapper."""
        num_prompts = 8
        wrapper = MultiScaleAttentionVPTWrapper(self.attention, num_prompts)
        
        self.assertEqual(wrapper.num_prompts, num_prompts)
        self.assertEqual(wrapper.dim_out, 96)
        self.assertIsInstance(wrapper.prompts, nn.Parameter)
        self.assertEqual(wrapper.prompts.shape, (1, num_prompts, 96))
    
    def test_attention_wrapper_forward(self):
        """Test attention wrapper forward pass."""
        num_prompts = 8
        wrapper = MultiScaleAttentionVPTWrapper(self.attention, num_prompts)
        wrapper.to(self.device)
        
        # Test forward pass
        output = wrapper(self.test_input)
        
        # Check output shape matches input
        self.assertEqual(output.shape, self.test_input.shape)
        
        # Check that output is different from input (attention should modify it)
        self.assertFalse(torch.allclose(output, self.test_input))
    
    def test_block_wrapper_creation(self):
        """Test creation of block wrapper."""
        num_prompts = 8
        wrapper = MultiScaleBlockVPTWrapper(self.block, num_prompts)
        
        self.assertEqual(wrapper.num_prompts, num_prompts)
        self.assertIsInstance(wrapper.attn, MultiScaleAttentionVPTWrapper)
        self.assertEqual(wrapper.dim, 96)
        self.assertEqual(wrapper.dim_out, 96)
    
    def test_block_wrapper_forward(self):
        """Test block wrapper forward pass."""
        num_prompts = 8
        wrapper = MultiScaleBlockVPTWrapper(self.block, num_prompts)
        wrapper.to(self.device)
        
        # Test forward pass
        output = wrapper(self.test_input)
        
        # Check output shape matches input
        self.assertEqual(output.shape, self.test_input.shape)
        
        # Check that output is different from input (block should modify it)
        self.assertFalse(torch.allclose(output, self.test_input))


class TestVPTEnabled(unittest.TestCase):
    """Test HieraVPT with VPT enabled."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create HieraVPT model with VPT enabled
        self.hiera_vpt_enabled = HieraVPT(
            embed_dim=96,
            num_heads=1,
            stages=(2, 3, 4, 2),  # Smaller for faster testing
            return_interm_layers=True,
            vpt_enabled=True,
            vpt_num_tokens=8
        )
        
        # Test input
        self.batch_size = 2
        self.input_shape = (self.batch_size, 3, 1024, 1024)
        self.test_input = torch.randn(*self.input_shape, device=self.device)
    
    def test_vpt_enabled_state(self):
        """Test that VPT is properly enabled."""
        self.assertTrue(self.hiera_vpt_enabled.vpt_enabled)
        self.assertEqual(self.hiera_vpt_enabled.vpt_num_tokens, 8)
        
        # Check that VPT parameters exist
        vpt_params = list(self.hiera_vpt_enabled.vpt_parameters())
        self.assertGreater(len(vpt_params), 0)
        
        # Check VPT info
        vpt_info = self.hiera_vpt_enabled.get_vpt_info()
        self.assertTrue(vpt_info['enabled'])
        self.assertEqual(vpt_info['num_tokens'], 8)
        self.assertGreater(vpt_info['vpt_param_count'], 0)
    
    def test_vpt_enabled_forward(self):
        """Test forward pass with VPT enabled."""
        self.hiera_vpt_enabled.to(self.device)
        self.hiera_vpt_enabled.eval()
        
        with torch.no_grad():
            outputs = self.hiera_vpt_enabled(self.test_input)
        
        # Check outputs
        self.assertIsInstance(outputs, list)
        self.assertGreater(len(outputs), 0)
        
        # Check output shapes
        for output in outputs:
            self.assertEqual(output.shape[0], self.batch_size)
            self.assertGreater(output.shape[1], 0)  # Channels
            self.assertGreater(output.shape[2], 0)  # Height
            self.assertGreater(output.shape[3], 0)  # Width
    
    def test_gradient_flow(self):
        """Test that gradients flow correctly to VPT parameters only."""
        self.hiera_vpt_enabled.to(self.device)
        self.hiera_vpt_enabled.train()
        
        # Forward pass
        outputs = self.hiera_vpt_enabled(self.test_input)
        
        # Create a dummy loss
        loss = sum(output.sum() for output in outputs)
        
        # Backward pass
        loss.backward()
        
        # Check that VPT parameters have gradients
        vpt_params = list(self.hiera_vpt_enabled.vpt_parameters())
        for param in vpt_params:
            self.assertIsNotNone(param.grad)
            self.assertFalse(torch.all(param.grad == 0))
        
        # Check that non-VPT parameters don't have gradients (are frozen)
        for name, param in self.hiera_vpt_enabled.named_parameters():
            if not name.startswith('blocks.') or ('attn.prompts' not in name and 'attn.kv_prompts' not in name):
                self.assertFalse(param.requires_grad)


class TestVPTUtils(unittest.TestCase):
    """Test VPT utility functions."""
    
    def test_initialize_prompts(self):
        """Test prompt initialization."""
        num_prompts = 8
        embedding_dim = 96
        
        # Test normal initialization
        prompts = initialize_prompts(num_prompts, embedding_dim, init_method="normal")
        self.assertEqual(prompts.shape, (1, num_prompts, embedding_dim))
        
        # Test uniform initialization
        prompts = initialize_prompts(num_prompts, embedding_dim, init_method="uniform")
        self.assertEqual(prompts.shape, (1, num_prompts, embedding_dim))
        
        # Test xavier initialization
        prompts = initialize_prompts(num_prompts, embedding_dim, init_method="xavier")
        self.assertEqual(prompts.shape, (1, num_prompts, embedding_dim))
        
        # Test invalid method
        with self.assertRaises(ValueError):
            initialize_prompts(num_prompts, embedding_dim, init_method="invalid")
    
    def test_validate_vpt_compatibility(self):
        """Test VPT compatibility validation."""
        # Create a compatible model
        model = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2))
        
        is_compatible, warnings = validate_vpt_compatibility(model, num_prompts=8)
        self.assertTrue(is_compatible)
        self.assertEqual(len(warnings), 0)
        
        # Test with invalid num_prompts
        is_compatible, warnings = validate_vpt_compatibility(model, num_prompts=0)
        self.assertFalse(is_compatible)
        self.assertGreater(len(warnings), 0)
        
        # Test with very large num_prompts
        is_compatible, warnings = validate_vpt_compatibility(model, num_prompts=200)
        self.assertTrue(is_compatible)  # Should still be compatible
        self.assertGreater(len(warnings), 0)  # But with warning
    
    def test_count_vpt_parameters(self):
        """Test VPT parameter counting."""
        # Create model with VPT disabled
        model_disabled = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=False)
        counts_disabled = count_vpt_parameters(model_disabled)
        
        self.assertEqual(counts_disabled['vpt_parameters'], 0)
        self.assertGreater(counts_disabled['total_parameters'], 0)
        
        # Create model with VPT enabled
        model_enabled = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=True, vpt_num_tokens=8)
        counts_enabled = count_vpt_parameters(model_enabled)
        
        self.assertGreater(counts_enabled['vpt_parameters'], 0)
        self.assertGreater(counts_enabled['total_parameters'], counts_enabled['vpt_parameters'])
    
    def test_create_vpt_optimizer(self):
        """Test VPT optimizer creation."""
        model = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=True, vpt_num_tokens=8)
        
        # Test AdamW optimizer
        optimizer = create_vpt_optimizer(model, optimizer_class="AdamW")
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        
        # Test Adam optimizer
        optimizer = create_vpt_optimizer(model, optimizer_class="Adam")
        self.assertIsInstance(optimizer, torch.optim.Adam)
        
        # Test SGD optimizer
        optimizer = create_vpt_optimizer(model, optimizer_class="SGD")
        self.assertIsInstance(optimizer, torch.optim.SGD)
        
        # Test invalid optimizer
        with self.assertRaises(ValueError):
            create_vpt_optimizer(model, optimizer_class="Invalid")
        
        # Test with model without VPT
        model_no_vpt = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=False)
        with self.assertRaises(ValueError):
            create_vpt_optimizer(model_no_vpt)
    
    def test_verify_gradient_flow(self):
        """Test gradient flow verification."""
        # Test with VPT enabled
        model_enabled = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=True, vpt_num_tokens=8)
        results = verify_gradient_flow(model_enabled)
        
        self.assertTrue(results['vpt_params_trainable'])
        self.assertTrue(results['backbone_params_frozen'])
        
        # Test with VPT disabled
        model_disabled = HieraVPT(embed_dim=96, stages=(2, 3, 4, 2), vpt_enabled=False)
        results = verify_gradient_flow(model_disabled)
        
        self.assertFalse(results['vpt_params_trainable'])
    
    def test_format_vpt_info(self):
        """Test VPT info formatting."""
        # Test disabled VPT
        info_disabled = {'enabled': False}
        formatted = format_vpt_info(info_disabled)
        self.assertIn("Disabled", formatted)
        
        # Test enabled VPT
        info_enabled = {
            'enabled': True,
            'num_tokens': 8,
            'num_blocks': 11,
            'vpt_param_count': 1000,
            'total_param_count': 50000
        }
        formatted = format_vpt_info(info_enabled)
        self.assertIn("Enabled", formatted)
        self.assertIn("8", formatted)
        self.assertIn("11", formatted)
        self.assertIn("1,000", formatted)
        self.assertIn("50,000", formatted)
    
    def test_estimate_memory_overhead(self):
        """Test memory overhead estimation."""
        estimates = estimate_memory_overhead(
            num_prompts=8,
            embedding_dim=96,
            num_blocks=11,
            batch_size=2,
            sequence_length=4096
        )
        
        self.assertIn('prompt_parameters_mb', estimates)
        self.assertIn('kv_projection_mb', estimates)
        self.assertIn('activation_overhead_mb', estimates)
        self.assertIn('attention_overhead_mb', estimates)
        self.assertIn('total_overhead_mb', estimates)
        
        # All values should be positive
        for value in estimates.values():
            self.assertGreaterEqual(value, 0)


class TestVPTWeights(unittest.TestCase):
    """Test VPT weight saving and loading."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model with VPT enabled
        self.model = HieraVPT(
            embed_dim=96,
            stages=(2, 3, 4, 2),
            vpt_enabled=True,
            vpt_num_tokens=8
        )
        self.model.to(self.device)
    
    def test_save_load_vpt_weights(self):
        """Test saving and loading VPT weights."""
        with tempfile.NamedTemporaryFile(suffix='.vpt.pt', delete=False) as tmp_file:
            vpt_path = tmp_file.name
        
        try:
            # Save VPT weights
            self.model.save_vpt_weights(vpt_path, extra_meta={'task': 'test'})
            
            # Check that file exists
            self.assertTrue(os.path.exists(vpt_path))
            
            # Create new model and load weights
            new_model = HieraVPT(
                embed_dim=96,
                stages=(2, 3, 4, 2),
                vpt_enabled=False  # Start with VPT disabled
            )
            new_model.to(self.device)
            
            # Load VPT weights (should enable VPT automatically)
            new_model.load_vpt_weights(vpt_path)
            
            # Check that VPT is now enabled
            self.assertTrue(new_model.vpt_enabled)
            self.assertEqual(new_model.vpt_num_tokens, 8)
            
            # Check that parameters match
            original_params = dict(self.model.named_parameters())
            new_params = dict(new_model.named_parameters())
            
            for name in original_params:
                if 'attn.prompts' in name or 'attn.kv_prompts' in name:
                    # Move both parameters to CPU for comparison
                    original_param = original_params[name].cpu()
                    new_param = new_params[name].cpu()
                    torch.testing.assert_close(
                        original_param, new_param, atol=1e-6, rtol=1e-6
                    )
        
        finally:
            # Clean up
            if os.path.exists(vpt_path):
                os.unlink(vpt_path)
    
    def test_save_vpt_weights_disabled(self):
        """Test that saving VPT weights fails when VPT is disabled."""
        model_disabled = HieraVPT(
            embed_dim=96,
            stages=(2, 3, 4, 2),
            vpt_enabled=False
        )
        
        with tempfile.NamedTemporaryFile(suffix='.vpt.pt', delete=False) as tmp_file:
            vpt_path = tmp_file.name
        
        try:
            with self.assertRaises(RuntimeError):
                model_disabled.save_vpt_weights(vpt_path)
        finally:
            if os.path.exists(vpt_path):
                os.unlink(vpt_path)


if __name__ == '__main__':
    unittest.main()
