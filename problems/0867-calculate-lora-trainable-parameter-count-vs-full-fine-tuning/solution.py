
def lora_param_count(num_layers: int, d_model: int, num_target_matrices: int, rank: int) -> dict:
    """Compute LoRA vs full fine-tuning parameter counts."""
    # Bx A x (num_layers / num_target_matrices_per_layer)
    lora_params = (num_layers * num_target_matrices) * ((d_model * rank) +  (rank * d_model))
    # Full-fine-tuning (num_layers x d_model x d_model)
    full_params = d_model * d_model * num_layers * num_target_matrices

    return {
        "lora_params" : lora_params, 
        "full_params" : full_params, 
        "compression_ratio" : full_params / lora_params
    }
