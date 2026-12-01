import torch
from torch.utils.data import Dataset
from torch.distributions import Categorical, MultivariateNormal, MixtureSameFamily


class GMMDataset(Dataset):
    def __init__(self, n_samples, weights, means, covs):
        """
        Initialize the Gaussian Mixture Model Dataset.
        
        Args:
            n_samples: Number of samples.
            weights: Weights. Shape (k,).
            means: Means. Shape (k, d).
            covs: Covariance matrices. Shape (k, d, d).
        """
        super().__init__()
        self.n_samples = n_samples

        mix = Categorical(probs=weights)
        comp = MultivariateNormal(loc=means, covariance_matrix=covs)    # A batch of k distributions.

        self.y = mix.sample((self.n_samples,))  # shape (n,)
        x = comp.sample((self.n_samples,))   # shape (n, k, d, d)
        self.x = x[torch.arange(self.n_samples), self.y]    # shape (n, d, d)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        return self.x[index], self.y[index]