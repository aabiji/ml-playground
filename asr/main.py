import dataset
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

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

