"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
from scipy import special, spatial, stats
import numpy as np
import warnings
from joblib import Parallel, delayed

from tigramite.independence_tests.independence_tests_base import (
    CondIndTest, _gamma_mom_pvalue)

def _restricted_permutation(T, shuffle_neighbors, neighbors, order):
    """Restricted permutation of the local permutation test (Runge, 2018):
    in the given order, each sample takes the first not yet used of its
    (shuffled) neighbours; if all are used, the last one is reused.

    Parameters
    ----------
    T : int
        Number of samples.
    shuffle_neighbors : int
        Number of neighbours to consider.
    neighbors : array of shape (T, k) or sequence of index arrays
        Shuffled neighbour indices of each sample.
    order : array of int
        Order in which the samples are processed.

    Returns
    -------
    restricted_permutation : array of shape (T,)
        Index of the sample whose value each sample takes.
    """
    restricted_permutation = np.zeros(T, dtype=np.int32)
    used_mask = np.zeros(T, dtype=bool)
    for sample_index in order:
        candidates = neighbors[sample_index]
        n_candidates = min(shuffle_neighbors, len(candidates))
        m = 0
        use = int(candidates[m])
        while used_mask[use] and m < n_candidates - 1:
            m += 1
            use = int(candidates[m])
        restricted_permutation[sample_index] = use
        used_mask[use] = True
    return restricted_permutation


class CMIknn(CondIndTest):
    r"""Conditional mutual information test based on nearest-neighbor estimator.

    Conditional mutual information is the most general dependency measure coming
    from an information-theoretic framework. It makes no assumptions about the
    parametric form of the dependencies by directly estimating the underlying
    joint density. The test here is based on the estimator in  S. Frenzel and B.
    Pompe, Phys. Rev. Lett. 99, 204101 (2007), combined with a shuffle test to
    generate  the distribution under the null hypothesis of independence first
    used in [3]_. The knn-estimator is suitable only for variables taking a
    continuous range of values. For discrete variables use the CMIsymb class.

    Notes
    -----
    CMI is given by

    .. math:: I(X;Y|Z) &= \int p(z)  \iint  p(x,y|z) \log
                \frac{ p(x,y |z)}{p(x|z)\cdot p(y |z)} \,dx dy dz

    Its knn-estimator is given by

    .. math:: \widehat{I}(X;Y|Z)  &=   \psi (k) + \frac{1}{T} \sum_{t=1}^T
            \left[ \psi(k_{Z,t}) - \psi(k_{XZ,t}) - \psi(k_{YZ,t}) \right]

    where :math:`\psi` is the Digamma function.  This estimator has as a
    parameter the number of nearest-neighbors :math:`k` which determines the
    size of hyper-cubes around each (high-dimensional) sample point. Then
    :math:`k_{Z,},k_{XZ},k_{YZ}` are the numbers of neighbors in the respective
    subspaces.

    :math:`k` can be viewed as a density smoothing parameter (although it is
    data-adaptive unlike fixed-bandwidth estimators). For large :math:`k`, the
    underlying dependencies are more smoothed and CMI has a larger bias,
    but lower variance, which is more important for significance testing. Note
    that the estimated CMI values can be slightly negative while CMI is a non-
    negative quantity.

    This method requires the scipy.spatial.cKDTree package.

    References
    ----------

    .. [3] J. Runge (2018): Conditional Independence Testing Based on a
           Nearest-Neighbor Estimator of Conditional Mutual Information.
           In Proceedings of the 21st International Conference on Artificial
           Intelligence and Statistics.
           http://proceedings.mlr.press/v84/runge18a.html

    Parameters
    ----------
    knn : int or float, optional (default: 0.1)
        Number of nearest-neighbors which determines the size of hyper-cubes
        around each (high-dimensional) sample point. If smaller than 1, this is
        computed as a fraction of T, hence knn=knn*T. For knn larger or equal to
        1, this is the absolute number. The default was 0.2 before version
        6.0. In numerical experiments with the local permutation test, 0.1
        had equal or slightly higher power than 0.2 and was faster. For
        strongly autocorrelated time series smaller values make the test
        anticonservative. Use knn=0.2 for such data if the false positive
        rate matters more than power.

    shuffle_neighbors : int, optional (default: 5)
        Number of nearest-neighbors within Z for the shuffle surrogates which
        determines the size of hyper-cubes around each (high-dimensional) sample
        point. Smaller values make the test more conservative and cost power.
        If X and Y both depend strongly on a common direction of a
        multi-dimensional Z, the test can be anticonservative for any choice.
        Smaller values help if Z explains a moderate part of the variance
        of X and Y, but not if Z explains most of it.

    transform : {'ranks', 'standardize',  'uniform', False}, optional
        (default: 'ranks')
        Whether to transform the array beforehand by transforming to ranks,
        standardizing or transforming to uniform marginals.

    workers : int (optional, default = -1)
        Number of workers to use for scipy cKDTree query parallelization. If -1
        is given all processors are used. Default: -1.

    n_jobs : int (optional, default = 1)
        Number of parallel workers (joblib) for the shuffle surrogate loop.
        The default 1 runs the surrogate loop serially, which is the
        cooperative choice when the test runs inside an already-parallel
        outer loop (e.g. run_bootstrap_of). If -1 is given all processors
        are used; when ``n_jobs != 1``, scipy tree queries use a single worker
        per surrogate to avoid oversubscription. Results are independent of
        n_jobs for a fixed seed.

    null_fit : {None, 'normal', 'gamma'}, optional (default: None)
        If None, the empirical surrogate distribution is used to compute
        the p-value (default behavior). If 'normal' or 'gamma', a parametric
        distribution is fit to the null samples:

            * 'normal': Fit a Gaussian N(μ, σ²) to the null distribution.
            * 'gamma' : Fit a three-parameter Gamma(a, loc, scale) by the
              method of moments (Pearson type III: a = 4/g^2,
              scale = s*g/2, loc = m - a*scale from the null's mean m,
              standard deviation s and skewness g); a null without right
              skew (g <= 1e-3) is fitted by a normal. The unconstrained
              three-parameter maximum-likelihood fit is not used: its
              likelihood is unbounded as loc -> min(null) with a < 1, and it
              can return large p-values for statistics far above every
              surrogate.

        This can reduce the number of required surrogate samples for
        significance testing, but may lead to miscalibrated p-values if
        the parametric family is a poor fit.

    permute : {'Y', 'X'}, optional (default: 'Y')
        Which variable to permute in the restricted shuffle test.

        - 'Y': shuffle Y within Z-neighborhoods (default). This is often
          preferable when Z is chosen as (approximate) parents of Y.
        - 'X': shuffle X within Z-neighborhoods. (This is the version
          mentioned in the AISTATS paper J. Runge (2018).)

        If Z is empty, X is shuffled by a plain random permutation, or by
        blocks if ``sig_blocklength`` is given (see below).

    model_selection_folds : int (optional, default = 3)
        Number of folds in cross-validation used in model selection.

    sig_blocklength : int or None, optional (default: None)
        Only used if Z is empty. None (default): X is shuffled by a plain
        random permutation. For strongly autocorrelated X and Y this null is
        too narrow (temporal neighbours bias the kNN estimate upwards, which
        the permutation removes) and the test rejects true independences
        too often, already for moderately autocorrelated processes. An integer shuffles blocks of this
        length instead.

    significance : str, optional (default: 'shuffle_test')
        Type of significance test to use. For CMIknn only 'fixed_thres' and
        'shuffle_test' are available.

    **kwargs :
        Arguments passed on to parent class CondIndTest.
    """
    @property
    def measure(self):
        """
        Concrete property to return the measure of the independence test
        """
        return self._measure

    def __init__(self,
                 knn=0.1,
                 shuffle_neighbors=5,
                 significance='shuffle_test',
                 transform='ranks',
                 workers=-1,
                 n_jobs=1,
                 model_selection_folds=3,
                 null_fit=None,
                 permute='Y',
                 **kwargs):
        # Set the member variables
        self.knn = knn
        self.shuffle_neighbors = shuffle_neighbors
        self.transform = transform
        self._measure = 'cmi_knn'
        self.two_sided = False
        self.residual_based = False
        self.recycle_residuals = False
        self.workers = workers
        self.n_jobs = n_jobs
        self.null_fit = null_fit
        self.permute = permute
        self.model_selection_folds = model_selection_folds
        # Call the parent constructor
        CondIndTest.__init__(self, significance=significance, **kwargs)
        # Print some information about construction
        if self.verbosity > 0:
            if self.knn < 1:
                print("knn/T = %s" % self.knn)
            else:
                print("knn = %s" % self.knn)
            print("shuffle_neighbors = %d\n" % self.shuffle_neighbors)
            print(f"Restricted shuffle permutes: {self.permute}")
            if self.null_fit is not None:
                print("Using parametric null fit:", self.null_fit)

    def _effective_surrogate_n_jobs(self, T):
        """Return effective job count for shuffle surrogates (serial for tiny work)."""
        if self.n_jobs == 1:
            return 1
        if self.sig_samples < 10 or T < 50:
            return 1
        return self.n_jobs

    def _get_nearest_neighbors(self, array, xyz, knn, rng=None, tree_workers=None):
        """Returns nearest neighbors according to Frenzel and Pompe (2007).

        Retrieves the distances eps to the k-th nearest neighbors for every
        sample in joint space XYZ and returns the numbers of nearest neighbors
        within eps in subspaces Z, XZ, YZ.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        knn : int or float
            Number of nearest-neighbors which determines the size of hyper-cubes
            around each (high-dimensional) sample point. If smaller than 1, this
            is computed as a fraction of T, hence knn=knn*T. For knn larger or
            equal to 1, this is the absolute number.

        rng : numpy.random.Generator, optional (default: None)
            Random number generator for the tie-breaking noise. If None,
            ``self.random_state`` is used.

        tree_workers : int, optional (default: None)
            Number of workers for the scipy cKDTree queries. If None,
            ``self.workers`` is used.

        Returns
        -------
        k_xz, k_yz, k_z : tuple of arrays of shape (T,)
            Nearest neighbors in subspaces.
        """

        array = array.astype(np.float64)
        xyz = xyz.astype(np.int32)

        dim, T = array.shape

        if rng is None:
            rng = self.random_state
        if tree_workers is None:
            tree_workers = self.workers

        # Work on a float64 copy so the caller's array is never modified
        # (the tie-breaking noise and the transform below are in place).
        array = array.astype(np.float64)

        # Add noise to destroy ties...
        array += (1E-6 * array.std(axis=1).reshape(dim, 1)
                  * rng.random((array.shape[0], array.shape[1])))

        if self.transform == 'standardize':
            # Standardize
            array = array.astype(np.float64)
            array -= array.mean(axis=1).reshape(dim, 1)
            std = array.std(axis=1)
            for i in range(dim):
                if std[i] != 0.:
                    array[i] /= std[i]
            # Constant variables are removed before the test: run_test and
            # run_test_raw return the p-value 1 if all of X or Y are constant.
            # A row with zero standard deviation here (a direct call of this
            # function) is not divided by it.
            if np.any(std == 0.) and self.verbosity > 0:
                warnings.warn("Possibly constant array!")
        elif self.transform == 'uniform':
            array = self._trafo2uniform(array)
        elif self.transform == 'ranks':
            array = array.argsort(axis=1).argsort(axis=1).astype(np.float64)

        array = array.T

        # Compute distance to k-th nearest neighbor, excluding the point itself, hence k=[knn+1]
        tree_xyz = spatial.cKDTree(array)
        epsarray = tree_xyz.query(array, k=[knn+1], p=np.inf,
                                  workers=tree_workers)[0][:, 0].astype(np.float64)
        # print("epsarray", epsarray)

        # To search neighbors < eps instead of <= eps, we need to reduce eps by a bit
        epsarray = np.multiply(epsarray, 0.999999999)
        # print("epsarray", epsarray)

        # Subsample indices
        x_indices = np.where(xyz == 0)[0]
        y_indices = np.where(xyz == 1)[0]
        z_indices = np.where(xyz == 2)[0]

        # Find nearest neighbors in subspaces
        xz = array[:, np.concatenate((x_indices, z_indices))]
        tree_xz = spatial.cKDTree(xz)
        k_xz = tree_xz.query_ball_point(xz, r=epsarray, p=np.inf, workers=tree_workers, return_length=True)

        yz = array[:, np.concatenate((y_indices, z_indices))]
        tree_yz = spatial.cKDTree(yz)
        k_yz = tree_yz.query_ball_point(yz, r=epsarray, p=np.inf, workers=tree_workers, return_length=True)

        if len(z_indices) > 0:
            z = array[:, z_indices]
            tree_z = spatial.cKDTree(z)
            k_z = tree_z.query_ball_point(z, r=epsarray, p=np.inf, workers=tree_workers, return_length=True)
        else:
            # Number of neighbors is T when z is empty.
            k_z = np.full(T, T, dtype=np.float64)


        # print("knn", knn)
        # print("k_xz", k_xz)
        # print("k_yz", k_yz)
        # print("k_z", k_z)
        return k_xz, k_yz, k_z

    def get_dependence_measure(self, array, xyz, data_type=None, rng=None,
                               tree_workers=None):
        """Returns CMI estimate as described in Frenzel and Pompe PRL (2007).

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        rng : numpy.random.Generator, optional (default: None)
            Random number generator for the tie-breaking noise. If None,
            ``self.random_state`` is used.

        tree_workers : int, optional (default: None)
            Number of workers for the scipy cKDTree queries. If None,
            ``self.workers`` is used.

        Returns
        -------
        val : float
            Conditional mutual information estimate.
        """

        dim, T = array.shape

        if self.knn < 1:
            knn_here = max(1, int(self.knn*T))
        else:
            knn_here = max(1, int(self.knn))


        k_xz, k_yz, k_z = self._get_nearest_neighbors(array=array,
                                                      xyz=xyz,
                                                      knn=knn_here,
                                                      rng=rng,
                                                      tree_workers=tree_workers)

        val = special.digamma(knn_here) - (special.digamma(k_xz) +
                                           special.digamma(k_yz) -
                                           special.digamma(k_z)).mean()

        return val


    def get_shuffle_significance(self, array, xyz, value,
                                 return_null_dist=False, 
                                 data_type=None):
        """Returns p-value for nearest-neighbor shuffle significance test.

        For non-empty Z, overwrites get_shuffle_significance from the parent
        class  which is a block shuffle test, which does not preserve
        dependencies of X and Y with Z. Here the parameter shuffle_neighbors is
        used to permute only those values :math:`y_i` and :math:`y_j` for which
        :math:`z_j` is among the nearest neighbors of :math:`z_i`. If Z is
        empty (or shuffle_neighbors >= T), X is shuffled by a plain random
        permutation, or, if ``sig_blocklength`` is an integer, by blocks of
        this length. In the paper X is permuted, but permuting Y is
        preferable when Z is chosen as (approximate) parents of Y.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        value : number
            Value of test statistic for unshuffled estimate.

        return_null_dist : bool
            Whether to additionally return the full null distribution along
            with the p-value.

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        Returns
        -------
        pval : float
            p-value
        """
        dim, T = array.shape

        # Skip shuffle test if value is above threshold
        # if value > self.minimum threshold:
        #     if return_null_dist:
        #         return 0., None
        #     else:
        #         return 0.

        # max_neighbors = max(1, int(max_neighbor_ratio*T))
        x_indices = np.where(xyz == 0)[0]
        y_indices = np.where(xyz == 1)[0]
        z_indices = np.where(xyz == 2)[0]

        if len(z_indices) > 0 and self.shuffle_neighbors < T:
            if self.verbosity > 2:
                print("            nearest-neighbor shuffle significance "
                      "test with n = %d and %d surrogates" % (
                      self.shuffle_neighbors, self.sig_samples))

            # Get nearest neighbors around each sample point in Z
            z_array = array[z_indices, :].copy()
            dim_z = len(z_indices)

            if self.transform == 'standardize':
                # Standardize
                z_array = z_array.astype(np.float64)
                z_array -= z_array.mean(axis=1).reshape(dim_z, 1)
                std = z_array.std(axis=1)
                for i in range(dim_z):
                    if std[i] != 0.:
                        z_array[i] /= std[i]
                # Constant variables are removed before the test: run_test and
                # run_test_raw return the p-value 1 if all of X or Y are constant.
                # A row with zero standard deviation here (a direct call of this
                # function) is not divided by it.
                if np.any(std == 0.) and self.verbosity > 0:
                    warnings.warn("Possibly constant array!")
            elif self.transform == 'uniform':
                z_array = self._trafo2uniform(z_array)
            elif self.transform == 'ranks':
                z_array = z_array.argsort(axis=1).argsort(axis=1).astype(np.float64)

            z_array = z_array.T

            tree_xyz = spatial.cKDTree(z_array)
            neighbors = tree_xyz.query(z_array,
                                       k=self.shuffle_neighbors,
                                       p=np.inf,
                                       eps=0.)[1].astype(np.int32)

            effective_n_jobs = self._effective_surrogate_n_jobs(T)
            tree_workers = 1 if effective_n_jobs != 1 else self.workers
            seeds = self.random_state.integers(
                0, np.iinfo(np.int32).max, size=self.sig_samples)

            if effective_n_jobs == 1:
                null_dist = np.zeros(self.sig_samples)
                for sam, seed in enumerate(seeds):
                    null_dist[sam] = self._cmiknn_shuffle_surrogate(
                        seed=seed,
                        array=array,
                        xyz=xyz,
                        neighbors=neighbors,
                        x_indices=x_indices,
                        y_indices=y_indices,
                        T=T,
                        tree_workers=tree_workers,
                    )
            else:
                null_dist = np.array(Parallel(n_jobs=effective_n_jobs)(
                    delayed(self._cmiknn_shuffle_surrogate)(
                        seed=seed,
                        array=array,
                        xyz=xyz,
                        neighbors=neighbors,
                        x_indices=x_indices,
                        y_indices=y_indices,
                        T=T,
                        tree_workers=tree_workers,
                    ) for seed in seeds
                ))

        else:
            # Empty Z: plain permutation (block length 1) unless a block
            # length is given explicitly.
            null_dist = \
                    self._get_shuffle_dist(array, xyz,
                                           self.get_dependence_measure,
                                           sig_samples=self.sig_samples,
                                           sig_blocklength=(
                                               1 if self.sig_blocklength is None
                                               else self.sig_blocklength),
                                           verbosity=self.verbosity)

        if self.null_fit == 'normal':
            mu, sigma = stats.norm.fit(null_dist)
            pval = 1.0 - stats.norm.cdf(value, loc=mu, scale=sigma)
        elif self.null_fit == 'gamma':
            pval = _gamma_mom_pvalue(value, null_dist)
        else:
            # fallback: empirical Monte Carlo
            pval = float(np.sum(null_dist >= value) + 1) / (self.sig_samples + 1)        

        if return_null_dist:
            # Sort
            null_dist.sort()
            return pval, null_dist
        return pval


    def get_conditional_entropy(self, array, xyz):
        """Returns the nearest-neighbor conditional entropy estimate of H(X|Y).

        Parameters
        ---------- 
        array : array-like
            data array with X, Y in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,). Here only uses 0 for X and 
            1 for Y.

        Returns
        -------
        val : float
            Entropy estimate.
        """


        dim, T = array.shape

        if self.knn < 1:
            knn_here = max(1, int(self.knn*T))
        else:
            knn_here = max(1, int(self.knn))


        array = array.astype(np.float64)

        # Add noise to destroy ties...
        array += (1E-6 * array.std(axis=1).reshape(dim, 1)
                  * self.random_state.random((array.shape[0], array.shape[1])))

        if self.transform == 'standardize':
            # Standardize
            array = array.astype(np.float64)
            array -= array.mean(axis=1).reshape(dim, 1)
            std = array.std(axis=1)
            for i in range(dim):
                if std[i] != 0.:
                    array[i] /= std[i]
            # Constant variables are removed before the test: run_test and
            # run_test_raw return the p-value 1 if all of X or Y are constant.
            # A row with zero standard deviation here (a direct call of this
            # function) is not divided by it.
            if np.any(std == 0.) and self.verbosity > 0:
                warnings.warn("Possibly constant array!")
        elif self.transform == 'uniform':
            array = self._trafo2uniform(array)
        elif self.transform == 'ranks':
            array = array.argsort(axis=1).argsort(axis=1).astype(np.float64)

        # Compute conditional entropy as H(X|Y) = H(X) - I(X;Y)

        # First compute H(X)
        # Use cKDTree to get distances eps to the k-th nearest neighbors for
        # every sample in joint space X with maximum norm
        x_indices = np.where(xyz == 0)[0]
        y_indices = np.where(xyz == 1)[0]

        dim_x = int(np.where(xyz == 0)[0][-1] + 1)
        if 1 in xyz:
            dim_y = int(np.where(xyz == 1)[0][-1] + 1 - dim_x)
        else:
            dim_y = 0


        x_array = array[x_indices, :].T.copy()
        tree_xyz = spatial.cKDTree(x_array)
        epsarray = tree_xyz.query(x_array, k=[knn_here+1], p=np.inf,
                                  eps=0., workers=self.workers)[0][:, 0].astype(np.float64)

        h_x = - special.digamma(knn_here) + special.digamma(T) + dim_x * np.log(2.*epsarray).mean()

        # Then compute MI(X;Y)
        if dim_y > 0:
            xyz_here = np.array([index for index in xyz if index == 0 or index == 1])
            array_xy = array[list(x_indices) + list(y_indices), :]
            i_xy = self.get_dependence_measure(array_xy, xyz_here)
        else:
            i_xy = 0.

        h_x_y = h_x - i_xy

        return h_x_y

    def _cmiknn_shuffle_surrogate(self, seed, array, xyz, neighbors,
                                   x_indices, y_indices, T, tree_workers=1):
        """Compute one shuffle surrogate CMI value with deterministic RNG.

        Named distinctly from the base ``_compute_shuffle_surrogate`` (generic
        block-shuffle) on purpose: this is CMIknn's k-NN restricted-permutation
        surrogate with an incompatible signature. Sharing the name shadows the
        base method, so CMIknn's low-dimensional fallback to the base
        ``_get_shuffle_dist`` would dispatch here with block-shuffle arguments
        (and a ``limit_threads`` kwarg it does not accept). Keep them separate.
        """
        rng = np.random.default_rng(seed)
        neighbors_here = neighbors.copy()

        order = rng.permutation(T).astype(np.int32)
        for i in range(len(neighbors_here)):
            rng.shuffle(neighbors_here[i])

        restricted_permutation = self.get_restricted_permutation(
            T=T,
            shuffle_neighbors=self.shuffle_neighbors,
            neighbors=neighbors_here,
            order=order)

        array_shuffled = np.copy(array)
        if self.permute == 'X':
            for i in x_indices:
                array_shuffled[i] = array[i, restricted_permutation]
        else:
            for i in y_indices:
                array_shuffled[i] = array[i, restricted_permutation]

        return self.get_dependence_measure(
            array_shuffled, xyz, rng=rng, tree_workers=tree_workers)


    def _gamma_mom_pvalue(self, value, null_dist):
        """p-value from a three-parameter Gamma fitted to null_dist by the
        method of moments; see :func:`_gamma_mom_pvalue`."""
        return _gamma_mom_pvalue(value, null_dist)
    def get_restricted_permutation(self, T, shuffle_neighbors, neighbors, order):

        return _restricted_permutation(T, shuffle_neighbors, neighbors, order)

    def get_model_selection_criterion(self, j, parents, tau_max=0, criterion='bic',
                                      cut_off='2xtau_max'):
        """Returns a cross-validation-based score for nearest-neighbor estimates.

        Fits a nearest-neighbor model of the parents to variable j and returns
        the score. The lower, the better the fit. Here used to determine
        optimal hyperparameters in PCMCI(pc_alpha or fixed thres).

        Parameters
        ----------
        j : int
            Index of target variable in data array.

        parents : list
            List of form [(0, -1), (3, -2), ...] containing parents.

        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.

        criterion : str, optional (default: 'bic')
            Not used: the score is minus the cross-validated R^2 of a
            nearest-neighbour regression, which, like AIC, measures
            predictive accuracy. Accepted for a uniform signature across
            tests.

        cut_off : {'2xtau_max', 'max_lag', 'tau_max', 'max_lag_or_tau_max'}
            How many samples to cutoff at the beginning. See construct_array().

        Returns
        -------
        score : float
            Model score.
        """

        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.model_selection import cross_val_score

        Y = [(j, 0)]
        X = [(j, 0)]   # dummy variable here
        Z = parents
        array, xyz, _ = self.dataframe.construct_array(X=X, Y=Y, Z=Z,
                                                    tau_max=tau_max,
                                                    mask_type=self.mask_type,
                                                    return_cleaned_xyz=False,
                                                    do_checks=True,
                                                    cut_off=cut_off,
                                                    verbosity=self.verbosity)
        dim, T = array.shape

        # Standardize
        array = array.astype(np.float64)
        array -= array.mean(axis=1).reshape(dim, 1)
        std = array.std(axis=1)
        for i in range(dim):
            if std[i] != 0.:
                array[i] /= std[i]
        if np.any(std == 0.) and self.verbosity > 0:
            warnings.warn("Possibly constant array!")

        predictor_indices =  list(np.where(xyz==2)[0])
        predictor_array = array[predictor_indices, :].T
        # Target is only first entry of Y, ie [y]
        target_array = array[np.where(xyz==1)[0][0], :]

        if predictor_array.size == 0:
            # Regressing on ones if empty parents
            predictor_array = np.ones(T).reshape(T, 1)

        if self.knn < 1:
            knn_here = max(1, int(self.knn*T))
        else:
            knn_here = max(1, int(self.knn))

        knn_model = KNeighborsRegressor(n_neighbors=knn_here)
        
        scores = cross_val_score(estimator=knn_model, 
            X=predictor_array, y=target_array, cv=self.model_selection_folds, n_jobs=self.workers)
        
        # print(scores)
        return -scores.mean()
