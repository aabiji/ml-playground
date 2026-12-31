# [Autoencoders](https://www.deeplearningbook.org/contents/autoencoders.html)
An autoencoder is a neural network that is trained to reconstruct its input.

$x \to f(x) \to h \to g(x) \to x$, where $f(x)$ is the encoder, and $g(x)$ is the decoder.

The model is trained using a loss function $L(x, g(f(x)))$ that penalizes $g(f(x))$
from being too dissimilar to $x$, like MSE. When $h$ has a smaller dimension than $x$
the model is referred to as an undercomplete autoencoder, (referred to as
overcomplete in the opposite case). Autoencoders fail to learn anything useful
when the encoder and decoder are given too much capacity; regularize the model
by adding terms to the loss function to circumvent this.

- Sparse autoencoder: Autoencoder with an extra term added to the loss function
to force $h$ to be sparse: $L(x, g(f(x))) + \Omega(h)$
- Denoising autoencoder: Autoencoder trained on corrupted inputs with the goal
of predicting the original inputs.
- Contractive autoencoder: Autoencoder tasked with learning features that don't change
  when inputs change slightly. $L(x, g(f(x))) + \lambda \sum_{i} ||\nabla_x h_i||^2$
- Latent variable: A hidden variable that is estimated from the raw input.
- Latent space: A multi-dimensional coordinate space where the latent variables live.

---

With CelebA:
1. 2X downsampling Conv2d -> FFN -> FFN -> 2X Upsample model with 256 dim hidden layer and 512 sample batch for 50 epochs.

Next: interpolate with CelebA and then with MNIST and compare the difference in quality
---

**TODO for today**:
- Yesterday we did a few runs with MNIST, now run similar experiments on another dataset:
    - CelebA -> 64x64, STL-10 -> 96x96
    - Also, consider using MSE with SSIM or other loss functions: "MSE starts producing noticable blurry reconstructions at 64x64 and above"
  Should be able to give a decent answer to the first question.
  *On MNIST it seems like a 64 dim hidden layer is when we start to lose too much information*

- Learn the math behind PCA
  - Implement PCA from scratch
  - Use on mnist vs the other dataset to see if my frequency suspicions are valid
  - Use on the hidden layer actions to see if there's anything interesting we notice

- Actually sample the latent space and use the model.
  - How do we do that? How do reconstructions look like?
  - Are nearby points in input space nearby in latent space?
  - What output would we get if we randomly step through the latent space or go dimension by dimension?

- Read up some more on other experiments people have done with autoencoders.
  Write short answers to my questions. End by skimming through the VAE paper.
---

**Current project roadmap: Vanilla autoencoder -> DDPM**
The main goal of the project is not only to learn more about generative modelling, but improve my math skills and experimentation skills.

1. [ ] Implement an autoencoder and train on MNIST and CIFAR10 to answer these questions:

- What's the minimum capacity of h that still allows the input to be reconstructed with high fidelity. Essentially, how sparse can our autoencoder get before reconstruction deterioates?

- Does latent space have meaningful geometry?
 - Visualize the principal components of the latent as an excuse to learn PCA
 - Is my suspicion about MNIST being very low frequency valid?

- What happens when you interpolate the latent of the autoencoder?
  - Are nearby points in input space nearby in latent space?
  - What output would we get if we randomly step through the latent space or go dimension by dimension?

2. [ ] Read [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114), try to derive ELBO myself and then implement the model, come up with some probing questions and answer them.
3. [ ] Read [Denoising Diffusion Probabilistic Models](https://arxiv.org/pdf/2006.11239), implement the model, come up with some probing questions and answer them.
4. Read up on latest developments and different research directions in the subfield of generative modelling.