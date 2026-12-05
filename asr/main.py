import dataset
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
import torch.nn.functional as F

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
class GRULayer(nn.Module):
    def __init__(self, F, E, B):
        super().__init__()
        # Hidden state
        self.h = nn.Parameter(torch.zeros(B, 1, E, dtype=torch.float32))

        # Input projection matrices
        self.W_z = nn.Parameter(torch.rand(E, F))
        self.W_r = nn.Parameter(torch.rand(E, F))
        self.W_h = nn.Parameter(torch.rand(E, F))

        # Biases
        self.b_z = nn.Parameter(torch.rand(1, E))
        self.b_r = nn.Parameter(torch.rand(1, E))
        self.b_h = nn.Parameter(torch.rand(1, E))

        # Gate matrices
        self.U_z = nn.Parameter(torch.rand(E, E))
        self.U_r = nn.Parameter(torch.rand(E, E))
        self.U_h = nn.Parameter(torch.rand(E, E))

    # x: input shape = Batch size x Input Embedding dimension
    def forward(self, x):
        # FIXME: these shapes are completely wrong...
        # Update gate
        print(x.shape, (x @ self.W_z + self.h @ self.U_z).shape, self.b_z.shape)
        z = (x @ self.W_z + self.h @ self.U_z + self.b_z).sigmoid()
        # Reset gate
        r = (x @ self.W_r + self.h @ self.U_r + self.b_r).sigmoid()
        # Candidate hidden state
        m = (x @ self.W_h + (r * self.h) @ self.U_h + self.b_h).tanh()
        # Update hidden state
        self.h = (1 - z) * self.h + z * m
        return self.h.clone()

"""
Input:  B x T x F, batched spectrograms
Output: (T/4) x B x C, logarithmized probability distribution over the
                       outputted token for each downsampled input time frame
- B = batch size
- E = embedding dimension
- T = # of time frames
- F = # of mel frequency bins
- C = # of output classes (vocabulary + blank token)
"""
# TODO: first check that this runs, then check that it runs correctly and good training is evidence of that
# TODO: after that, work on a basic inference demo and measure initial WER
class BaselineGRU(nn.Module):
    def __init__(self, F, E, C, B, n_layers):
        super().__init__()
        
        # Downsample the input spectrogram across time by ~4x in order to improve
        # efficiency. [Squeezeformer](https://arxiv.org/pdf/2206.00888) shows that
        # most time frames within the input would be highly redundant once processed
        # by the model anyways, so there should be no downside to doing this.
        # TODO: wait, we're running convolutions over padded space too!
        self.downsample = nn.Conv2d(B, B, 5, stride=(4, 1), padding=2, groups=B)

        # Convert frequency bins into projections
        self.embed = nn.Linear(F, E)

        # TODO: hidden states should have the same embedding dimensions as the input, right?
        self.layers = nn.ModuleList([GRULayer(E, E, B) for _ in range(n_layers)])

        # Convert processed embeddings into class outputs
        self.output = nn.Linear(E, C)

    def downsampled_frame_lengths(self, in_lengths):
        kernel_size, padding, stride = 5, 2, 4
        return ((in_lengths - kernel_size + 2 * padding) // stride) + 1

    def forward(self, x):
        x = self.downsample(x)
        x = self.embed(x)

        # At each time step, each layer takes as input the previous
        # layer's output and the layer's previous hidden state. ex:
        #  b  →  b  →  b
        #  ↑     ↑     ↑
        #  a  →  a  →  a
        #  ↑     ↑     ↑
        # x_1   x_2   x_3
        B, T, E = x.shape
        probs = torch.zeros(T, B, E)

        for t in range(T):
            layer_out = x[:, t, :].clone()
            print(layer_out.shape, x.shape)
            for layer in self.layers:
                layer_out = layer(layer_out)
            output[t] = layer_out

        return F.log_softmax(probs, dim=-1)


epochs, batch_size = 10, 2
mel_freqs, embed_dim, vocab_size, n_layers = 80, 64, 255, 4
dataset_folder = ".cache/LibriSpeech/dev-clean"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

librispeech = dataset.LibriSpeech(dataset_folder, True)
loader = DataLoader(dataset=librispeech, batch_size=batch_size,
                    shuffle=True, collate_fn=dataset.collate_fn)

loss_func = nn.CTCLoss()
model = BaselineGRU(mel_freqs, embed_dim, vocab_size + 1, batch_size, n_layers).to(device)
optimizer = AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01)
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

model.train()
for epoch in range(epochs):
    avg_loss = 0

    for batch in loader:
        specs, spec_lengths, txts, txt_lengths = batch
        specs, spec_lengths = specs.to(device), spec_lengths.to(device)
        txts, txt_lengths = txts.to(device), txt_lengths.to(device)
        optimizer.zero_grad()

        prediction = model(specs)
        print(prediction.shape)
        pred_lengths = model.downsampled_frame_lengths(spec_lengths)

        loss = loss_func(prediction, txts, pred_lengths, txt_lengths)
        loss.backward()
        optimizer.step()

        avg_loss += loss.item()
        print(f"Batch loss: {loss.item()}")

    print(f"Epoch: {epoch}, Loss: {avg_loss}")
    scheduler.step()

