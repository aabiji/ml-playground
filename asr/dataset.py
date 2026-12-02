import torch
import librosa
from pathlib import Path
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

def load_audio_sample(audio_path, sample_rate=16000, n_mels=80,
                     n_fft=512, win_len_ms=25, hop_len_ms=10, eps=1e-8):
    # Load audio samples, convert it to a MEL spectrogram
    win_len_samples = int(win_len_ms * sample_rate / 1000)
    hop_len_samples = int(hop_len_ms * sample_rate / 1000)

    audio, _ = librosa.load(audio_path, sr=sample_rate)
    spec = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmax=sample_rate // 2,
        hop_length=hop_len_samples, win_length=win_len_samples)

    # Log normalize (mean and std of each mel band over time)
    log_spec = torch.log(torch.from_numpy(spec) + eps)
    mean = log_spec.mean(dim=1, keepdim=True)
    std = log_spec.std(dim=1, keepdim=True)
    z_spec = (log_spec - mean) / (std + eps)
    return z_spec.T.contiguous() # Spectrograms are now T x F

def spec_augment(spec, n_f_masks=2, max_f_mask=0.1,
                n_t_masks=2, max_t_mask=0.3, eps=1e-8):
    t_len, f_len = spec.shape

    # Frequency masking
    for _ in range(n_f_masks):
        f_mask_len = torch.randint(0, int(max_f_mask * f_len), size=(1,))
        f = torch.randint(0, f_len - f_mask_len, size=(1,))
        spec[:, f:f+f_mask_len] = 0

    # Time masking
    for _ in range(n_t_masks):
        t_mask_len = torch.randint(0, int(max_t_mask * t_len), size=(1,))
        t = torch.randint(0, t_len - t_mask_len, size=(1,))
        spec[t:t+t_mask_len, :] = 0

    return spec

class LibriSpeech(Dataset):
    def __init__(self, folder, is_train):
        super().__init__()
        transcripts = list(Path(folder).glob("*/*/*.trans.txt"))

        def map_sample(line):
            if len(line) == 0:
                return None
            sample_id = line.split(" ")[0]
            nested_folders = sample_id[:sample_id.rfind("-")].replace("-", "/")
            sample_path = f"{nested_folders}/{sample_id}.flac"
            return (f"{folder}/{sample_path}", line[len(sample_id)+1:])

        self.is_train = is_train
        self.samples = []
        for file_path in transcripts:
            with open(file_path, "r") as file:
                lines = file.read().split("\n")
                items = list(filter(lambda x: x is not None, map(map_sample, lines)))
                self.samples.extend(items)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio_path, text = self.samples[idx]
        tokens = torch.tensor(list(text.encode("ascii")), dtype=torch.long)
        spec = load_audio_sample(audio_path)
        if self.is_train:
            spec = spec_augment(spec)
        return spec, tokens

def collate_fn(batch):
    spectrograms, transcripts = zip(*batch)
    spec_lens = torch.tensor([s.shape[0] for s in spectrograms])
    transcript_lens = torch.tensor([len(t) for t in transcripts])
    padded_specs = pad_sequence(spectrograms, batch_first=True, padding_value=0.0)
    padded_transcripts = pad_sequence(transcripts, batch_first=True, padding_value=0)
    return padded_specs, spec_lens, padded_transcripts, transcript_lens

