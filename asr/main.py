import dataset
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

"""
Baseline model
- 4x conv downsampling in time
- Spectrogram -> Embedding
- 4 unidirectional GRU layers
- linear layer
- CTC head
"""

"""
[GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit)

At each step, the new hidden state is an elementwise interpolation between the previous hidden state and
a new candidate state. The update gate decides, per dimension, how much hidden state to overwrite with
the new candidate state. The reset gate decides, per dimension, how much of the old hidden state is used
to compute the new candidate state.

-> 1 forward pass for all x_t, 1 set of weights used during the forward pass
-> x_t is a `1 x n_mels` vector taken from the spectrogram at time t
   Heavy downsampling is needed to make this practical considering how large T can get
-> 1 hidden state per time step, but each overwrites the last. z_t and r_t are computed each step

Remember:
-> Each sample sequence length is different so we should be cognizant of how much we're stepping
   for each sample in the batch. Use a binary mask to zero at padded positions in the loss so that they
   do not contribute to the gradient.
-> Should consider grouping samples of similar length together so that we don't waste time dealing with
   padding. However, we're just using GRUs as a baseline on a small dataset, so it's not necessary.
"""

dataset_folder = ".cache/LibriSpeech/dev-clean"
librispeech = dataset.LibriSpeech(dataset_folder, True)
loader = DataLoader(dataset=librispeech, batch_size=2,
                    shuffle=True, collate_fn=dataset.collate_fn)

samples, sample_lens, tokens, token_lens = next(iter(loader))
fig, axes = plt.subplots(2, 1, figsize=(10, 16))

img0 = axes[0].imshow(samples[0], aspect="auto")
fig.colorbar(img0, ax=axes[0])

img1 = axes[1].imshow(samples[1], aspect="auto")
fig.colorbar(img1, ax=axes[1])

fig.savefig("my_plot.png", dpi=300, bbox_inches="tight")
plt.close(fig)

