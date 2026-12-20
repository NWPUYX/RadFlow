"""Estimate a shared detector offset using learned clean-scene covariance."""

import torch
from torch import nn


def band_profiles(image, bands):
    return torch.cat([band.mean(-2) for band in image.tensor_split(bands, dim=-2)], dim=1)


def smooth_covariance(values):
    neighbors = torch.cat((values[:1], values, values[-1:]))
    return .5*values + .25*(neighbors[:-2] + neighbors[2:])


class SpectralColumnPrior(nn.Module):
    """Learn scene covariance across disjoint row bands, then estimate their shared offset."""

    def __init__(self, width=640, bands=4, sigma=.053):
        super().__init__()
        self.width, self.bands, self.sigma = width, bands, sigma
        self.register_buffer('weights', torch.zeros(width//2+1, bands, dtype=torch.complex64))

    @torch.no_grad()
    def fit(self, clean):
        if clean.size(-1) != self.width or clean.size(1) != 1:
            raise ValueError('Spectral prior requires native grayscale training frames')
        spectra = torch.fft.rfft(band_profiles(clean, self.bands), norm='ortho')
        covariance = torch.einsum('bsf,btf->fst', spectra, spectra.conj()) / clean.size(0)
        covariance = smooth_covariance(covariance)
        identity = torch.eye(self.bands, device=clean.device, dtype=covariance.dtype)
        common_mode = torch.ones_like(covariance[..., :1])
        inverse = torch.linalg.solve(covariance + (2/255)**2 * identity, common_mode).squeeze(-1)
        normalizer = self.sigma**-2 + inverse.sum(-1, keepdim=True).real
        weights = inverse.conj() / normalizer
        weights[0] = 0
        self.weights.copy_(weights)

    def forward(self, corrected, prior, valid):
        if corrected.size(-1) != self.width:
            raise ValueError('Spectral prior requires the trained detector width')
        residuals, usable = [], []
        for observed, reference, mask in zip(corrected.tensor_split(self.bands, dim=-2),
                                             prior.tensor_split(self.bands, dim=-2),
                                             valid.tensor_split(self.bands, dim=-2), strict=True):
            count = mask.sum(-2)
            residuals.append(reference.mean(-2) + ((observed-reference)*mask).sum(-2)/count.clamp_min(1))
            usable.append(count >= .35 * observed.size(-2))
        spectra = torch.fft.rfft(torch.cat(residuals, dim=1), norm='ortho')
        common = torch.einsum('fs,bsf->bf', self.weights, spectra)
        offset = torch.fft.irfft(common, n=self.width, norm='ortho')[:, None, None, :]
        return offset, torch.stack(usable).all(0).unsqueeze(-2)


class SpectralResidualPrior(nn.Module):
    """Fit a regularized spectral predictor of a frozen model's remaining column error."""

    def __init__(self, width=640, bands=4):
        super().__init__()
        self.width, self.bands = width, bands
        self.register_buffer('weights', torch.zeros(width//2+1, 2*bands, dtype=torch.complex64))

    def features(self, corrected, prior, valid, offset):
        discrepancies, profiles, usable = [], [], []
        for observed, reference, mask in zip(corrected.tensor_split(self.bands, dim=-2),
                                             prior.tensor_split(self.bands, dim=-2),
                                             valid.tensor_split(self.bands, dim=-2), strict=True):
            count = mask.sum(-2)
            discrepancies.append(((observed-reference-offset)*mask).sum(-2)/count.clamp_min(1))
            profiles.append(reference.mean(-2))
            usable.append(count >= .35 * observed.size(-2))
        return torch.cat(discrepancies + profiles, dim=1), torch.stack(usable).all(0).unsqueeze(-2)

    @torch.no_grad()
    def fit(self, features, targets):
        predictors = torch.fft.rfft(features, norm='ortho')
        expected = torch.fft.rfft(targets, norm='ortho')
        covariance = torch.einsum('bcf,bdf->fcd', predictors, predictors.conj()) / features.size(0)
        cross = torch.einsum('bcf,bf->fc', predictors, expected.conj()) / features.size(0)
        covariance = smooth_covariance(covariance)
        cross = smooth_covariance(cross)
        diag = covariance.diagonal(dim1=-2, dim2=-1).real
        regularizer = torch.diag_embed(.12*diag + (2/255)**2)
        weights = torch.linalg.solve(covariance + regularizer, cross.unsqueeze(-1)).squeeze(-1).conj()
        weights[0] = 0
        self.weights.copy_(weights)

    def forward(self, corrected, prior, valid, offset):
        features, usable = self.features(corrected, prior, valid, offset)
        frequency = torch.einsum('fs,bsf->bf', self.weights, torch.fft.rfft(features, norm='ortho'))
        return torch.fft.irfft(frequency, n=self.width, norm='ortho')[:, None, None, :], usable
