from typing import Callable, Dict, Optional, Tuple
import lmdb
import torch
import pdb
import numpy as np
from torch.utils.data import Dataset
from random import randint
from sklearn.preprocessing import QuantileTransformer
# from protobuf.data_example import AudioExample
import gin
import sys
import src.pitch_to_audio_utils as p2a

TensorDict = Dict[str, torch.Tensor]

@gin.configurable
class SequenceDataset(Dataset):

    def __init__(
            self,
            db_path: str,
            task_fn: Optional[Callable[[TensorDict], TensorDict]] = None,
            device: Optional[torch.device] = None
        ) -> None:
        super().__init__()
        self._env = None
        self._keys = None
        self._db_path = db_path
        self.task_fn = task_fn
        self.device = device

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        # pdb.set_trace()
        with self.env.begin() as txn:
            ae = AudioExample(txn.get(self.keys[index]))
        ae = ae.as_dict()
        if self.task_fn is not None:
            ae = self.task_fn(ae)
        if self.device is not None:
            ae = {k: torch.tensor(v, device=self.device) for k, v in ae.items()}
        return ae

    @property
    def env(self):
        if self._env is None:
            self._env = lmdb.open(
                self._db_path,
                lock=False,
                readahead=False,
            )
        return self._env

    @property
    def keys(self):
        if self._keys is None:
            with self.env.begin(write=False) as txn:
                self._keys = list(txn.cursor().iternext(values=False))
            self._keys = self._keys
        return self._keys
    
class MelPitchDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __iter__(self):
        for batch in super().__iter__():
            # Apply online transform to each sample in the batch
            audio, f0 = batch

            # generate mel spectrogram
            mel = p2a.audio_to_normalized_mels(audio)   # doing mel conversion here since it is done in a batch and thus presumably faster

            yield zip(mel, f0)

@gin.configurable
def pitch_read_w_downsample(
    inputs: TensorDict, 
    seq_len: int, 
    decoder_key: str, 
    min_norm_pitch: int, 
    transpose_pitch: Optional[int] = None, 
    time_downsample: int = 1, 
    pitch_downsample: int = 1, 
    qt_transform: Optional[QuantileTransformer] = None,
    min_clip: int = 200,
    max_clip: int = 600,
    add_noise_to_silence: bool = False
    ):
    # pdb.set_trace()
    # print(min_norm_pitch, seq_len, transpose_pitch, qt_transform)
    data = inputs[decoder_key]["data"]
    if seq_len is not None:
        start = randint(0, data.shape[0] - seq_len*time_downsample - 1)
        end = start + seq_len*time_downsample
        f0 = inputs[decoder_key]['data'][start:end:time_downsample].copy()
    else:
        f0 = data.copy()

    # normalize pitch
    f0[f0 == 0] = np.nan
    norm_f0 = f0.copy()
    norm_f0[~np.isnan(norm_f0)] = (1200) * np.log2(norm_f0[~np.isnan(norm_f0)] / 440)
    del f0

    # descretize pitch
    norm_f0[~np.isnan(norm_f0)] = np.around(norm_f0[~np.isnan(norm_f0)])
    norm_f0[~np.isnan(norm_f0)] = norm_f0[~np.isnan(norm_f0)] - (min_norm_pitch)

    norm_f0[~np.isnan(norm_f0)] = norm_f0[~np.isnan(norm_f0)] // pitch_downsample + 1 # reserve 0 for silence
    # data augmentation
    if transpose_pitch:
        transpose_amt = randint(-transpose_pitch, transpose_pitch)  # in cents
        transposed_values = norm_f0[~np.isnan(norm_f0)] + (transpose_amt//pitch_downsample)
        norm_f0[~np.isnan(norm_f0)] = transposed_values

    # clip values HACK to change
    norm_f0[~np.isnan(norm_f0)] = np.clip(norm_f0[~np.isnan(norm_f0)], min_clip, max_clip)
    
    # add silence token of min_clip - 4
    if add_noise_to_silence:
        norm_f0[np.isnan(norm_f0)] = min_clip - 4 + np.clip(np.random.normal(size=norm_f0[np.isnan(norm_f0)].shape), -3, 3) # making sure noise is between -3 and 3 and thus won't spill into pitched values
    else:
        norm_f0[np.isnan(norm_f0)] = min_clip - 4

    if qt_transform:
        qt_inp = norm_f0.reshape(-1, 1)
        norm_f0 = qt_transform.transform(qt_inp).reshape(-1)

    return norm_f0.reshape(1, -1)

def hz_to_cents(f0, ref=440, min_norm_pitch=0, pitch_downsample=1, min_clip=200, max_clip=600, silence_token=None):
    # pdb.set_trace()
    f0[f0 == 0] = np.nan
    norm_f0 = f0.copy()
    norm_f0[~np.isnan(norm_f0)] = (1200) * np.log2(norm_f0[~np.isnan(norm_f0)] / ref)
    # descretize pitch
    norm_f0[~np.isnan(norm_f0)] = np.around(norm_f0[~np.isnan(norm_f0)])
    norm_f0[~np.isnan(norm_f0)] = norm_f0[~np.isnan(norm_f0)] - (min_norm_pitch)
    norm_f0[~np.isnan(norm_f0)] = norm_f0[~np.isnan(norm_f0)] // pitch_downsample + 1 # reserve 0 for silence
    norm_f0[~np.isnan(norm_f0)] = np.clip(norm_f0[~np.isnan(norm_f0)], min_clip, max_clip) #HACK
    if silence_token is not None:
        norm_f0[np.isnan(norm_f0)] = silence_token



    return norm_f0

@gin.configurable
def mel_pitch(
        inputs: TensorDict, 
        min_norm_pitch: int, 
        audio_seq_len: int=None, 
        pitch_downsample: int = 1, 
        qt_transform: Optional[QuantileTransformer] = None,
        min_clip: int = 200,
        max_clip: int = 600,
        nfft: int = 2048,
        convert_audio_to_mel: bool = False
        ):
    hop_size = nfft // 4
    audio_data = inputs['audio']['data']
    audio_sr = inputs['audio']['sampling_rate']
    pitch_data = inputs['pitch']['data']
    pitch_sr = inputs['pitch']['sampling_rate']
    # pdb.set_trace()
    if audio_seq_len is not None:
        # if audio_seq_len is given, cuts audio/pitch else returns the entire chunk
        pitch_seq_len = np.around((audio_seq_len/audio_sr) * pitch_sr ).astype(int)
        pitch_start = randint(0, pitch_data.shape[0] - pitch_seq_len - 1)
        pitch_end = pitch_start + pitch_seq_len
        pitch_data = pitch_data[pitch_start:pitch_end]
        audio_start = np.around(pitch_start * audio_sr // pitch_sr).astype(int)
        audio_end = np.around(audio_start + audio_seq_len).astype(int)
        # pdb.set_trace()
        audio_data = audio_data[audio_start:audio_end]
    else:
        pitch_seq_len = np.around((audio_data.shape[0]/audio_sr) * pitch_sr ).astype(int)
    audio_data = p2a.audio_to_normalized_mels(torch.Tensor(audio_data).unsqueeze(0), qt=qt_transform).numpy()[0]

    pitch_data = hz_to_cents(pitch_data, min_norm_pitch=min_norm_pitch, pitch_downsample=pitch_downsample, min_clip=min_clip, max_clip=max_clip)

    if audio_seq_len is not None:
        # linearly interpolate pitch data to match audio sequence length, if audio_seq_len is given
        pitch_inds = np.linspace(0, pitch_data.shape[0], num=audio_seq_len//hop_size, endpoint=False) #check here
        pitch_data = np.interp(pitch_inds, np.arange(0, pitch_data.shape[0]), pitch_data)

    # replace nan (aka silences) with min_clip - 4
    pitch_data[np.isnan(pitch_data)] = min_clip - 4

    return audio_data, pitch_data
def running_average(signal, window_size):
    
    weights = np.ones(int(window_size)) / window_size
    pad_width = len(weights) // 2
    padded_signal = np.pad(signal, pad_width, mode='symmetric')
    # Perform the convolution
    smoothed_signal = np.convolve(padded_signal, weights, mode='valid')
    if window_size % 2 == 0:
        smoothed_signal = smoothed_signal[:-1]
    return smoothed_signal

@gin.configurable
def pitch_coarse_condition(
        inputs: TensorDict, 
        min_norm_pitch: int, 
        pitch_seq_len: int=None, 
        pitch_downsample: int = 1, 
        time_downsample: int = 1,
        qt_transform: Optional[QuantileTransformer] = None,
        min_clip: int = 200,
        max_clip: int = 600,
        add_noise: bool = True,
        avg_window_size: float = 1 # window size in seconds
        ):
    
    pitch_data = inputs['pitch']['data']
    if pitch_seq_len is not None:
        pitch_start = randint(0, pitch_data.shape[0] - pitch_seq_len*time_downsample - 1)
        pitch_end = pitch_start + pitch_seq_len*time_downsample
        pitch_data = pitch_data[pitch_start:pitch_end:time_downsample]
    pitch_data = hz_to_cents(pitch_data, min_norm_pitch=min_norm_pitch, pitch_downsample=pitch_downsample, min_clip=min_clip, max_clip=max_clip)

    # extract coarse pitch condition
    pitch_sr = inputs['pitch']['sampling_rate'] // time_downsample
    avg_pitch = running_average(pitch_data, np.around(pitch_sr * avg_window_size).astype(int))
    # replace nan (aka silences) with min_clip - 4
    if add_noise:
        pitch_data[np.isnan(pitch_data)] = min_clip - 4 + np.clip(np.random.normal(size=pitch_data[np.isnan(pitch_data)].shape), -3, 3) # making sure noise is between -3 and 3 and thus won't spill into pitched values
        avg_pitch[np.isnan(avg_pitch)] = min_clip - 4 + np.clip(np.random.normal(size=avg_pitch[np.isnan(avg_pitch)].shape), -3, 3) # making sure noise is between -3 and 3 and thus won't spill into pitched values
    else:
        pitch_data[np.isnan(pitch_data)] = min_clip - 4

    if qt_transform:
        # apply qt transform
        qt_inp = pitch_data.reshape(-1, 1)
        pitch_data = qt_transform.transform(qt_inp).reshape(-1)
        avg_qt_inp = avg_pitch.reshape(-1, 1)
        avg_pitch = qt_transform.transform(avg_qt_inp).reshape(-1)
    # pdb.set_trace()
    return pitch_data, avg_pitch

@gin.configurable
def mel_pitch_coarse_condition(
        inputs: TensorDict,
        min_norm_pitch: int, 
        audio_seq_len: int=None, 
        pitch_downsample: int = 1, 
        qt_transform: Optional[QuantileTransformer] = None,
        min_clip: int = 200,
        max_clip: int = 600,
        nfft: int = 2048,
        avg_window_size: float = 1 # duration of avg window in seconds
):
    mel, pitch = mel_pitch(inputs, min_norm_pitch, audio_seq_len, pitch_downsample, qt_transform, min_clip, max_clip, nfft)
    silence_token = min_clip - 4
    avg_pitch = pitch.copy()
    avg_pitch[pitch == silence_token] = np.nan
    
    time = mel.shape[1]/inputs['audio']['sampling_rate']
    pitch_sr = pitch.shape[0]/time

    avg_pitch = running_average(avg_pitch, np.around(pitch_sr*avg_window_size))
    avg_pitch[np.isnan(avg_pitch)] = silence_token

    return mel, pitch, avg_pitch

def load_cached_audio(
        inputs: TensorDict, 
        audio_len: Optional[float] = None,
    ) -> torch.Tensor: 

    audio_data = inputs['audio']['data']
    if audio_len is not None:
        audio_start = randint(0, audio_data.shape[1] - audio_len - 1)
        audio_end = audio_start + audio_len
        audio_data = audio_data[:, audio_start:audio_end]
    return torch.Tensor(audio_data)

# need to add a silence token / range, calculate pitch avg
def load_cached_dataset(
        inputs: TensorDict, 
        audio_len: float,
        return_singer: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]: 
    # pdb.set_trace()
    audio_sr = inputs['audio']['sampling_rate']
    audio_data = inputs['audio']['data']
    audio_start = randint(0, audio_data.shape[1] - audio_len - 1)
    audio_end = audio_start + audio_len
    audio_data = audio_data[:, audio_start:audio_end]

    pitch_sr = inputs['pitch']['sampling_rate']
    pitch_len = np.floor(audio_len / audio_sr * pitch_sr).astype(int)
    pitch_data = inputs['pitch']['data']
    pitch_start = np.floor(audio_start * pitch_sr / audio_sr).astype(int)
    pitch_end = pitch_start + pitch_len
    pitch_data = pitch_data[pitch_start:pitch_end]
    
    # interpolate data to match audio length
    pitch_inds = np.linspace(0, pitch_data.shape[0], num=audio_len, endpoint=False) #check here
    pitch_data = np.interp(pitch_inds, np.arange(0, pitch_data.shape[0]), pitch_data)

    if return_singer:
        singer = torch.Tensor([inputs['global_conditions']['singer']])
    else:
        singer = None
    
    # print(audio_data.shape, pitch_data.shape, singer.shape if singer is not None else None)
    return torch.Tensor(audio_data), torch.Tensor(pitch_data), singer
