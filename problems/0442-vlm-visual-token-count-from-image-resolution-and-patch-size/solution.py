import math


def pad_img_dim(img_dim, patch_size, pad_strat):
    img_dim_rem = img_dim % patch_size
    if img_dim_rem == 0:
        return img_dim
    else:
        if pad_strat == "pad":
            img_dim+= (patch_size - img_dim_rem)
        elif pad_strat == "truncate":
            img_dim-= img_dim_rem

    return img_dim


def compute_visual_tokens(image_height: int, image_width: int, patch_size: int,
                          max_resolution: int = None, add_cls_token: bool = True,
                          padding_strategy: str = 'pad') -> dict:
    """
    Compute the number of visual tokens a VLM produces for a given image.

    Args:
        image_height: Original image height in pixels.
        image_width: Original image width in pixels.
        patch_size: Side length of each square patch in pixels.
        max_resolution: If set, resize so longest side equals this value.
        add_cls_token: Whether a [CLS] token is prepended.
        padding_strategy: 'pad' to pad to patch multiple, 'truncate' to drop remainders.

    Returns:
        Dictionary with effective_height, effective_width, patches_h,
        patches_w, num_patches, total_tokens.
    """
    # Setup 
    H = image_height
    W = image_width
    p = patch_size 

    # Handling max res, Note: Prefer direct scaling as it keeps aspect ratio, no need to handle dims independently)
    if max_resolution:
        scale = min(1, max_resolution / max(H, W))
        H = round(H * scale)
        W = round(W * scale)

    # Apply padding (if required)
    H = pad_img_dim(H, patch_size, pad_strat=padding_strategy)
    W = pad_img_dim(W, patch_size, pad_strat=padding_strategy)

    # Calculate number of patches based on 'edited' H and W 
    H_p = H // p
    W_p = W // p
    num_patches = H_p * W_p
    num_toks = num_patches + int(add_cls_token)

    return {
        "effective_height" : H, 
        "effective_width" : W,
        "patches_h" : H_p,
        "patches_w" : W_p, 
        "num_patches": num_patches,
        "total_tokens": num_toks,
    }