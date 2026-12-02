import numpy as np


def sink_report(attn, hidden):
    """First-token attention share and max-activation statistics over the layers of a model (dict)."""
    
    f_attn_per_layer = np.mean(attn[:, :, :, 0], axis=(1, 2))
    f_attn = np.mean(f_attn_per_layer)
    max_act_per_layer = np.max(np.abs(hidden), axis=(1, 2))
    m_act = np.mean(max_act_per_layer)
    strongest_layer = int(np.argmax(f_attn_per_layer))

    return {
        "f_attn_per_layer": np.round(f_attn_per_layer, 4).tolist(),
        "f_attn": np.round(f_attn, 4),
        "max_act_per_layer": np.round(max_act_per_layer, 4).tolist(),
        "m_act" : np.round(m_act, 4),
        "strongest_layer": strongest_layer
    }