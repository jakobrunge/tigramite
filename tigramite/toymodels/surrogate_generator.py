"""Tigramite toymodels."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0
from __future__ import print_function
import math
import numpy as np
# Re-exported here, where they have always been importable from
from tigramite.data_processing import get_acf, get_block_length  # noqa: F401

from tigramite.toymodels import structural_causal_processes as toys



def generate_linear_model_from_data(dataframe, parents, tau_max, realizations=100, 
                generate_noise_from='covariance',  
                T_data = None,
                model_params=None,
                data_transform=None,
                mask_type='y',
                boot_blocklength=1,
                seed=42,
                verbosity=0):
    """
    Fits a (contemporaneous and lagged) linear SCM to data, computes
    residuals, and then generates surrogate realizations with noise drawn
    with replacement from residuals or from a multivariate normal.
    
    Parameters
    ----------
    dataframe : data object
        Tigramite dataframe object holding the data the linear SCM is fitted
        to. Must be in analysis_mode 'single'.
    parents : dict
        Dictionary of form {0:[(0, -1), (3, -2), ...], 1:[], ...} specifying
        the parents of each variable that are used as predictors in the
        linear model.
    tau_max : int
        Maximum time lag used when fitting the linear model.
    realizations : int, optional (default: 100)
        Number of surrogate realizations (datasets) to generate and yield.
    generate_noise_from : {'covariance', 'residuals'}
        Whether to generate the noise from a gaussian with same mean and covariance
        as residuals, or by drawing (with replacement) from the residuals.
    T_data : int, optional (default: None)
        Sample length of each generated surrogate realization. If None, the
        sample length of the input data is used.
    model_params : dict, optional (default: None)
        Optional keyword arguments passed to the sklearn LinearRegression
        model used for fitting. If None, an empty dictionary is used.
    data_transform : sklearn preprocessing object, optional (default: None)
        Transform applied to the data before fitting, e.g. StandardScaler.
    mask_type : str, optional (default: 'y')
        Masking mode passed to the model, indicating for which variables in
        the dependence measure the samples should be masked.
    boot_blocklength : int, or in {'cube_root', 'from_autocorrelation'}
        Block length for block-bootstrap, which only applies to
        generate_noise_from='residuals'. If 'from_autocorrelation', the block
        length is determined from the decay of the autocovariance and
        if 'cube_root' it is the cube root of the time series length.
    seed : int, optional (default: 42)
        Seed for RandomState (default_rng)
    verbosity : int, optional (default: 0)
        Level of verbosity.
    """

    from tigramite.models import Models
    from sklearn.linear_model import LinearRegression

    assert dataframe.analysis_mode == 'single'

    random_state = np.random.default_rng(seed)

    def lin_f(x): return x

    if model_params is None:
        model_params = {}

    N = dataframe.N
    T = dataframe.T[0]
    if T_data is None:
        T_data = T

    ## Estimate noise covariance matrix of residuals
    model = Models(dataframe=dataframe,
                     model=LinearRegression(**model_params),
                     data_transform=data_transform,
                     mask_type=mask_type,
                     verbosity=0)

    model.fit_full_model(all_parents=parents, tau_max=tau_max, return_data=True)

    links_coeffs = {}
    for j in range(N):
        links_coeffs[j] = []
        if len(parents[j]) > 0:
            for ipar, par in enumerate(parents[j]):
                links_coeffs[j].append(((par[0], int(par[1])), model.fit_results[j]['model'].coef_[ipar], lin_f))
                if verbosity > 0:
                    print(j, ((par[0], int(par[1])), np.round(model.fit_results[j]['model'].coef_[ipar], 2),) )

    model.predict_full_model(
                new_data=None,
                pred_params=None,
                cut_off='max_lag_or_tau_max')

    # Computes cov and mean, but internally also the residuals needed here
    cov, mean = model.get_residuals_cov_mean(new_data=None,
                pred_params=None,)

    if generate_noise_from == 'covariance':
        # cov = np.cov(overlapping_residuals, rowvar=0)
        # mean = np.mean(overlapping_residuals, axis=0)   # residuals should have zero mean due to prediction including constant
        if verbosity > 0:
            print('covariance')
            print(np.round(cov, 2))
            print('mean')
            print(np.round(mean, 2))

    overlapping_residuals = model.residuals
    len_residuals = len(overlapping_residuals)

    ## Construct linear Gaussian structural causal model with this noise structure and generate many realizations with same sample size as data
    transient_fraction = 0.2
    size = T_data + int(math.floor(transient_fraction*T_data))
    # datasets = {}

    if generate_noise_from == 'residuals':
        if boot_blocklength == 'cube_root':
            boot_blocklength = max(1, int(T_data**(1/3)))
        elif boot_blocklength == 'from_autocorrelation':
            boot_blocklength = \
                get_block_length(overlapping_residuals.T, xyz=np.zeros(N), mode='confidence')
        elif type(boot_blocklength) is int and boot_blocklength > 0:
            pass
        else:
            raise ValueError("boot_blocklength must be integer > 0, 'cube_root', or 'from_autocorrelation'")

        # Determine the number of blocks total, rounding up for non-integer
        # amounts
        n_blks = int(math.ceil(float(size) / boot_blocklength))
        if n_blks < 10:
            raise ValueError("Only %d block(s) for block-sampling, "  %n_blks +
                             "choose smaller boot_blocklength!")

    for r in range(realizations):
        if generate_noise_from == 'covariance':
            noises = random_state.multivariate_normal(mean=mean, cov=cov, size=size)
        elif generate_noise_from == 'residuals':

            # Get the starting indices for the blocks
            blk_strt = random_state.choice(np.arange(len_residuals - boot_blocklength), 
                size=n_blks, replace=True)

            # Get the empty array of block resampled values
            boot_draw = np.zeros(n_blks*boot_blocklength, dtype='int')
            # Fill the array of block resamples
            for i in range(boot_blocklength):
                boot_draw[i::boot_blocklength] = blk_strt + i
            # Cut to proper length
            draw = boot_draw[:size]
            # draw = np.random.randint(0, len(overlapping_residuals), size)    
            noises = overlapping_residuals[draw]

        else: raise ValueError("generate_noise_from has to be either 'covariance' or 'residuals'")

        dataset = toys.structural_causal_process(links=links_coeffs, noises=noises, T=T_data, 
                                                     transient_fraction=transient_fraction)[0]
        if np.any(np.isinf(dataset)):
            raise ValueError("Infinite data")

        yield dataset

    # return self   #datasets
