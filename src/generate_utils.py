import numpy as np
from typing import Optional
from sklearn.preprocessing import QuantileTransformer
import sys
import pdb
sys.path.append('../pitch-diffusion')
import torch
import gin
from src.model import UNet, UNetPitchConditioned
from functools import partial
import joblib
from src.dataset import hz_to_cents, pitch_read_w_downsample

def invert_pitch_read(pitch,
                  min_norm_pitch: int,
                  time_downsample: int,
                  pitch_downsample: int,
                  qt_transform: Optional[QuantileTransformer],
                  min_clip: int,
                  max_clip: int):
    try:
        pitch = pitch.detach().cpu().numpy()
    except:
        pass
    if qt_transform is not None:
        pitch = qt_transform.inverse_transform(pitch.reshape(-1, 1))
        pitch.reshape(1, -1)
    pitch[pitch < min_clip] = np.nan
    pitch[~np.isnan(pitch)] = (pitch[~np.isnan(pitch)] - 1) * pitch_downsample
    pitch[~np.isnan(pitch)] = pitch[~np.isnan(pitch)] + min_norm_pitch
    pitch[~np.isnan(pitch)] = 440 * 2**(pitch[~np.isnan(pitch)] / 1200)
    pitch[np.isnan(pitch)] = 0

    return pitch, 200//time_downsample

def invert_tonic(tonic: Optional[int] = None, 
                      min_norm_pitch: int = 0,
                      min_clip: int = 200,
                      pitch_downsample: int = 1,
                      ):
    tonic += min_clip
    tonic = pitch_downsample * (tonic - 1)
    tonic += min_norm_pitch
    tonic = 440 * 2**(tonic / 1200)
   
    return tonic

def load_processed_pitch(pitch,
                         audio_seq_len: int,
                         min_norm_pitch: int,
                         pitch_downsample: int,
                         min_clip: int,
                         max_clip: int,
                        ):
    # pdb.set_trace()
    pitch = hz_to_cents(pitch, min_norm_pitch=min_norm_pitch, min_clip=min_clip, max_clip=max_clip, pitch_downsample=pitch_downsample, silence_token=min_clip-4)
    pitch_inds = np.linspace(0, pitch.shape[0], num=audio_seq_len, endpoint=False)
    pitch = np.interp(pitch_inds, np.arange(0, pitch.shape[0]), pitch)
    return pitch

def load_pitch_model(config, ckpt, qt = None, prime_file=None, device='cuda'):
    gin.parse_config_file(config)
    model = UNet()
    model.load_state_dict(torch.load(ckpt, map_location='cuda')['state_dict'])  
    model.to(device)
    if qt is not None:
        qt = joblib.load(qt)
    if prime_file is not None:
        with gin.config_scope('val'): # probably have to change this
            with gin.unlock_config():
                gin.bind_parameter('dataset.pitch_read_w_downsample.qt_transform', qt)
        primes = np.load(prime_file, allow_pickle=True)['concatenated_array'][:, 0]
    else:
        primes = None
        task_fn = None
    task_fn = partial(pitch_read_w_downsample,
    seq_len=None)
    return model, qt, primes, task_fn

def load_audio_model(config, ckpt, qt = None, device='cuda'):
    gin.parse_config_file(config)
    model = UNetPitchConditioned() # there are no gin parameters for some reason
    model.load_state_dict(torch.load(ckpt, map_location='cuda')['state_dict'])  
    model.to(device)
    if qt is not None:
        qt = joblib.load(qt)

    return model, qt