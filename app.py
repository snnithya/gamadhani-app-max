import spaces
from gradio import Interface, Audio
import gradio as gr
import numpy as np
import torch
import subprocess
import librosa
import matplotlib.pyplot as plt
import pandas as pd
import os
from functools import partial
import gin
import sys
sys.path.append('./')
from src.generate_utils import invert_pitch_read, load_pitch_model, load_audio_model
import src.pitch_to_audio_utils as p2a
import torchaudio
from absl import app
from torch.nn.functional import interpolate
import pdb
import logging
import crepe
from hmmlearn import hmm
import time
import soundfile as sf

pitch_path = 'models/diffusion_pitch/'
# pitch_path = '/network/scratch/n/nithya.shikarpur/checkpoints/pitch-diffusion/corrected-attention-v3/4833583'
audio_path = 'models/pitch_to_audio/'
# audio_path = '/network/scratch/n/nithya.shikarpur/checkpoints/pitch-diffusion/corrected-attention-v3/4835364'
# db_path_audio = '/home/mila/n/nithya.shikarpur/scratch/pitch-diffusion/data/merged_data-finalest/cached-audio-pitch-16k'

device = 'cuda'

global_ind = -1
global_audios = np.array([0.0])
global_pitches = np.array([0])
singer = 3
audio_components = []
preprocessed_primes = []
selected_prime = None



def make_prime_npz(prime):
    np.savez('./temp/prime.npz', concatenated_array=[[prime]])

def load_pitch_fns():
    pitch_model, pitch_qt, _, pitch_task_fn = load_pitch_model(
        os.path.join(pitch_path, 'config.gin'), 
        os.path.join(pitch_path, 'last.ckpt'), 
        os.path.join(pitch_path, 'qt.joblib'),
        device=device
        )
    invert_pitch_fn = partial(
        invert_pitch_read,
        min_norm_pitch=gin.query_parameter('dataset.pitch_read_w_downsample.min_norm_pitch'),
        time_downsample=gin.query_parameter('dataset.pitch_read_w_downsample.time_downsample'),
        pitch_downsample=gin.query_parameter('dataset.pitch_read_w_downsample.pitch_downsample'),
        qt_transform=pitch_qt,
        min_clip=gin.query_parameter('dataset.pitch_read_w_downsample.min_clip'),
        max_clip=gin.query_parameter('dataset.pitch_read_w_downsample.max_clip')
    )
    return pitch_model, pitch_qt, pitch_task_fn, invert_pitch_fn

def interpolate_pitch(pitch, audio_seq_len):
    pitch = interpolate(pitch, size=audio_seq_len, mode='linear')
    # plt.plot(pitch[0].squeeze(0).detach().cpu().numpy())
    # plt.savefig(f"./temp/interpolated_pitch.png")
    # plt.close()
    return pitch

def load_audio_fns():
    ckpt = os.path.join(audio_path, 'last.ckpt')
    config = os.path.join(audio_path, 'config.gin')
    qt = os.path.join(audio_path, 'qt.joblib')
    # qt = '/home/mila/n/nithya.shikarpur/scratch/pitch-diffusion/data/merged_data-finalest/cached-audio-pitch-16k/qt.joblib'

    audio_model, audio_qt = load_audio_model(config, ckpt, qt, device=device)
    audio_seq_len = gin.query_parameter('%AUDIO_SEQ_LEN')

    invert_audio_fn = partial(
        p2a.normalized_mels_to_audio,
        qt=audio_qt,
        n_iter=200
    )

    return audio_model, audio_qt, audio_seq_len, invert_audio_fn

def predict_voicing(confidence):
    # https://github.com/marl/crepe/pull/26
    """
    Find the Viterbi path for voiced versus unvoiced frames.
    Parameters
    ----------
    confidence : np.ndarray [shape=(N,)]
        voicing confidence array, i.e. the confidence in the presence of
        a pitch
    Returns
    -------
    voicing_states : np.ndarray [shape=(N,)]
        HMM predictions for each frames state, 0 if unvoiced, 1 if
        voiced
    """
    # uniform prior on the voicing confidence
    starting = np.array([0.5, 0.5])

    # transition probabilities inducing continuous voicing state
    transition = np.array([[0.99, 0.01], [0.01, 0.99]])

    # mean and variance for unvoiced and voiced states
    means = np.array([[0.0], [1.0]])
    variances = np.array([[0.25], [0.25]])

    # fix the model parameters because we are not optimizing the model
    model = hmm.GaussianHMM(n_components=2)
    model.startprob_, model.covars_, model.transmat_, model.means_, \
    model.n_features = starting, variances, transition, means, 1

    # find the Viterbi path
    voicing_states = model.predict(confidence.reshape(-1, 1), [len(confidence)])

    return np.array(voicing_states)

def extract_pitch(audio, unvoice=True, sr=16000, frame_shift_ms=10, log=True):
    time, frequency, confidence, _ = crepe.predict(
      audio, sr=sr,
      viterbi=True,
      step_size=frame_shift_ms,
      verbose=0 if not log else 1)
    f0 = frequency
    if unvoice:
      is_voiced = predict_voicing(confidence)
      frequency_unvoiced = frequency * is_voiced
      f0 = frequency_unvoiced

    return time, f0, confidence

def generate_pitch(pitch, pitch_model, invert_pitch_fn, num_samples, num_steps, outfolder=None, processed_primes=None):
    noisy_pitch = torch.Tensor(pitch[:, :, :1200]).to(pitch_model.device) + (torch.normal(mean=0.0, std=0.4*torch.ones(( 1200)))).to(pitch_model.device)
    noisy_pitch = torch.clamp(noisy_pitch, -5.19, 5.19)
    samples = pitch_model.sample_sdedit(noisy_pitch, num_samples, num_steps)
    inverted_pitches = [invert_pitch_fn(samples.detach().cpu().numpy()[0])[0]]

    if outfolder is not None:
        os.makedirs(outfolder, exist_ok=True)
        # pdb.set_trace()
        for i, pitch in enumerate(inverted_pitches):
            flattened_pitch = pitch.flatten()
            pd.DataFrame({'f0': flattened_pitch}).to_csv(f"{outfolder}/{i}.csv", index=False)
            plt.plot(np.where(flattened_pitch == 0, np.nan, flattened_pitch))
            plt.savefig(f"{outfolder}/{i}.png")
            plt.close()
    return samples, inverted_pitches

def generate_audio(audio_model, f0s, invert_audio_fn, outfolder, singers=[3], num_steps=100):
    singer_tensor = torch.tensor(np.repeat(singers, repeats=f0s.shape[0])).to(audio_model.device)
    samples, _, singers = audio_model.sample_cfg(f0s.shape[0], f0=f0s, num_steps=num_steps, singer=singer_tensor, strength=3)
    audio = invert_audio_fn(samples)
    
    if outfolder is not None:
        os.makedirs(outfolder, exist_ok=True)
        for i, a in enumerate(audio):
            logging.log(logging.INFO, f"Saving audio {i}")
            torchaudio.save(f"{outfolder}/{i}.wav", torch.tensor(a).detach().unsqueeze(0).cpu(), 16000)
    return audio
    
@spaces.GPU(duration=120)
def generate(pitch, num_samples=2, num_steps=100, singers=[3], outfolder='temp', audio_seq_len=750, pitch_qt=None ):
    global global_ind, audio_components
    global preprocessed_primes
    # pdb.set_trace()
    logging.log(logging.INFO, 'Generate function')
    pitch, inverted_pitch = generate_pitch(pitch, pitch_model, invert_pitch_fn, 1, 100, outfolder=outfolder, processed_primes=selected_prime if global_ind != 0 else None)
    if pitch_qt is not None:
        def undo_qt(x, min_clip=200):
            pitch= pitch_qt.inverse_transform(x.reshape(-1, 1)).reshape(1, -1)
            pitch = np.around(pitch) # round to nearest integer, done in preprocessing of pitch contour fed into model
            pitch[pitch < 200] = np.nan
            return pitch
        pitch = torch.tensor(np.array([undo_qt(x) for x in pitch.detach().cpu().numpy()])).to(pitch_model.device)
    interpolated_pitch = interpolate_pitch(pitch=pitch, audio_seq_len=audio_seq_len)
    interpolated_pitch = torch.nan_to_num(interpolated_pitch, nan=196)
    interpolated_pitch = interpolated_pitch.squeeze(1) # to match input size by removing the extra dimension
    audio = generate_audio(audio_model, interpolated_pitch, invert_audio_fn, singers=singers, num_steps=100, outfolder=outfolder)
    # pdb.set_trace()
    audio = audio.detach().cpu().numpy()[:, :]
    pitch = pitch.detach().cpu().numpy()
    # state = [(16000, audio[0]), (16000, audio[1])]
    # pdb.set_trace()
    pitch_vals = np.where(pitch[0][:, 0] == 0, np.nan, pitch[0].flatten())
    fig1 = plt.figure()
    # plt.plot(np.arange(0, 400), pitch_vals[:400], figure=fig1, label='User Input')
    plt.plot(pitch_vals, figure=fig1, label='Pitch')
    # plt.legend(fig1)
    # state.append(fig1)
    plt.close(fig1)
    return (16000, audio[0]), fig1, pitch_vals

pitch_model, pitch_qt, pitch_task_fn, invert_pitch_fn = load_pitch_fns()
audio_model, audio_qt, audio_seq_len, invert_audio_fn = load_audio_fns()
partial_generate = partial(generate, num_samples=1, num_steps=100, singers=[3], outfolder=None, pitch_qt=pitch_qt)

@spaces.GPU(duration=180)
def set_prime_and_generate(audio, full_pitch, full_audio, full_user):
    global selected_prime, pitch_task_fn
    
    if audio is None:
        return None, None
    sr, audio = audio
    if len(audio) < 12*sr:
        audio = np.pad(audio, (0, 12*sr - len(audio)), mode='constant')
    
    audio = audio.astype(np.float32)
    audio /= np.max(np.abs(audio))
    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000) # convert only last 4 s
    mic_audio = audio.copy()
    audio = audio[-12*16000:]
    _, f0, _ = extract_pitch(audio)
    mic_f0 = f0.copy()
    f0 = pitch_task_fn({
        'pitch': {
            'data': f0,
            'sampling_rate': 100
        }
    }, qt_transform=pitch_qt)
    f0 = f0.reshape(1, 1, -1)
    f0 = torch.tensor(f0).to(pitch_model.device).float()
    audio, pitch, pitch_vals = partial_generate(f0)
    # pdb.set_trace()
    full_pitch = np.concatenate((full_pitch, mic_f0, pitch_vals))
    full_user = np.concatenate((full_user, ['User'] * len(mic_f0), ['Model'] * len(pitch_vals)))
    full_audio[1] = np.concatenate((full_audio[1], mic_audio, audio[1]))
    # pdb.set_trace()
    fig = plt.figure()
    plt.plot(np.arange(0, len(mic_f0)), mic_f0, label='User Input', figure=fig)
    plt.close(fig)
    return audio, full_pitch, full_audio, full_user, pitch

def save_session(full_pitch, full_audio, full_user):
    pass
    # os.makedirs(output_folder, exist_ok=True)
    # filename = f'session-{time.time()}'
    # logging.log(logging.INFO, f"Saving session to {filename}")
    # pd.DataFrame({'pitch': full_pitch, 'time': np.arange(0, len(full_pitch)/100, 0.01), 'user': full_user}).to_csv(os.path.join(output_folder, filename + '.csv'), index=False)
    # sf.write(os.path.join(output_folder, filename + '.wav'), full_audio[1], 16000)

with gr.Blocks() as demo:
    full_audio = gr.State((16000, np.array([])))
    full_pitch = gr.State(np.array([]))
    full_user = gr.State(np.array([]))
    with gr.Row():
        with gr.Column():    
            audio = gr.Audio(label="Input")
            sbmt = gr.Button()
            user_input = gr.Plot(label="User Input")
        with gr.Column():
            generated_audio = gr.Audio(label="Generated Audio")
            # generated_pitch = gr.Plot(label="Generated Pitch")
    sbmt.click(set_prime_and_generate, inputs=[audio, full_pitch, full_audio, full_user], outputs=[generated_audio, full_pitch, full_audio, full_user, user_input])
    save = gr.Button("Save Session")
    save.click(save_session, inputs=[full_pitch, full_audio, full_user])



def main(argv):
    # audio = np.random.randint(0, high=128, size=(44100*5), dtype=np.int16)
    # sr = 44100
    # pdb.set_trace()
    # p, a = set_prime_and_generate((sr, audio))
    
    demo.launch(share=True)

if __name__ == '__main__':
    app.run(main)
