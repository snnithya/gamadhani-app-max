import subprocess
import numpy as np
import pandas as pd
from typing import Iterable, Tuple, Callable
import multiprocessing
import functools
from itertools import repeat
from protobuf.data_example import AudioExample, DTYPE_TO_PRECISION
import librosa
import pdb
# from memory_profiler import profile

# @profile
def load_chunk(
    row: pd.Series,
    n_signal_audio: int,
    n_signal_pitch: int,
    sr_audio: int,
    sr_pitch: int,
    error_path: str = None,
    ) -> Iterable[np.ndarray]:
    audio_path = row['audio_path']
    csv_path = row['pitch_path']
    # print (audio_path, csv_path)
    # pdb.set_trace()
    try:
        chunk_csv = pd.read_csv(csv_path, chunksize=n_signal_pitch)
    except:
        if error_path is not None:
            with open(error_path, 'a') as f:
                f.write(f'Error reading {csv_path}\n')
        return
    chunk_iter = iter(chunk_csv)

    chunk_pitch = next(chunk_iter)
    f0 = chunk_pitch['filtered_f0'].fillna(0).to_numpy()

    # print('Number of chunks: ', pd.read_csv(csv_path).shape[0]//n_signal_pitch, '\n')
    while len(f0) == n_signal_pitch: 
        start_time = chunk_pitch['time'].values[0]
        # print(start_time, chunk_pitch['time'].values[-1] - ((n_signal_pitch - 1)/sr_pitch))
        assert abs(start_time - (chunk_pitch['time'].values[-1] - ((n_signal_pitch - 1)/sr_pitch))) < 1e-6 # check that no time stamps were skipped
        chunk_audio = librosa.load(audio_path, sr=sr_audio, offset=start_time, duration=n_signal_audio/sr_audio, dtype=np.float32)[0]
        assert chunk_audio.shape[0] == n_signal_audio
        # and len(f0) == n_signal_pitch:
        # chunk_audio /= 2**15
        # pdb.set_trace()
        yield chunk_audio, f0, row, start_time
        try:
            chunk_pitch = next(chunk_iter)
            f0 = chunk_pitch['filtered_f0'].fillna(0).to_numpy()
        except StopIteration:
            return


def flatmap(
        pool: multiprocessing.Pool,
        func: Callable,
        iterable: Iterable,
        queue_size: int,
        chunksize=None,
    ):
        queue = multiprocessing.Manager().Queue(maxsize=queue_size)
        pool.map_async(
            functools.partial(flat_mappper, func),
            zip(iterable, repeat(queue)),
            chunksize,
            lambda _: queue.put(None),
            lambda *e: print(e),
        )

        item = queue.get()
        while item is not None:
            # print(item)
            yield item
            item = queue.get()

def flat_mappper(func, arg):
    data, queue = arg
    for item in func(data):
        queue.put(item)

def batch(iterator: Iterable, batch_size: int):
    batch = []
    for elm in iterator:
        batch.append(elm)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if len(batch):
        yield batch

def preprocess_batch(
    preprocessed_array,
    sr_audio: int,
    sr_pitch: int,
):
    # pdb.set_trace()
    dtype = np.float32
    data_examples = [AudioExample() for _ in range(len(preprocessed_array))]
    for ae, data in zip(data_examples, preprocessed_array):
        # pdb.set_trace()
        audio_data, csv_data, row, start_time = data
        buffer_audio = ae.ae.buffers['audio']
        buffer_audio.data = audio_data.astype(dtype).tobytes()
        buffer_audio.shape.extend(audio_data.shape)
        buffer_audio.precision = DTYPE_TO_PRECISION[dtype]
        buffer_audio.sampling_rate = sr_audio
        buffer_audio.data_path = row['audio_path']
        buffer_audio.start_time = start_time

        buffer_csv = ae.ae.buffers['pitch']
        buffer_csv.data = csv_data.astype(dtype).tobytes()
        buffer_csv.shape.extend(csv_data.shape)
        buffer_csv.precision = DTYPE_TO_PRECISION[dtype]
        buffer_csv.sampling_rate = sr_pitch
        buffer_csv.data_path = row['pitch_path']
        buffer_csv.start_time = start_time

        ae.ae.global_conditions.tonic = row['tonic']
        ae.ae.global_conditions.raga = row['raga']
        ae.ae.global_conditions.singer = row['singer']

    return data_examples



