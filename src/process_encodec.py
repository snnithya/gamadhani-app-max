import gin
from sklearn.preprocessing import QuantileTransformer
from transformers import EncodecModel, AutoProcessor
import librosa as li

import pdb

@gin.configurable
def read_tokens(
        inputs, 
        encodec_model: EncodecModel,
        encodec_processor: AutoProcessor,
        target_bandwidth: int = 3
        ):
    # pdb.set_trace()
    audio = inputs['audio']['data']
    audio = li.resample(y=audio, orig_sr= inputs['audio']['sampling_rate'], target_sr=encodec_processor.sampling_rate)

    encodec_inputs = encodec_processor(raw_audio=audio, sampling_rate=encodec_processor.sampling_rate, return_tensors='pt')
    encodec_tokens = encodec_model.encode(encodec_inputs['input_values'], bandwidth=target_bandwidth).audio_codes

    return encodec_tokens.detach().cpu().numpy()
