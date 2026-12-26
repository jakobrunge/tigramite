"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import warnings
import math
import abc
import inspect
import numpy as np
from tigramite.data_processing import get_acf, get_block_length
from scipy import stats
import six
from hashlib import sha1
from joblib import Parallel, delayed
from tigramite._too_few_samples import (too_few_samples, note_untestable,
                                         note_nan_test)
from tigramite.warning_codes import _warn

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - threadpoolctl comes with scikit-learn
    import contextlib

    @contextlib.contextmanager
    def _threadpool_limits(limits=None, user_api=None):
        # No-op fallback if threadpoolctl is unavailable: the surrogate loop
        # still runs, just without the inner BLAS-thread cap.
        yield


def _accepts_keyword(func, keyword):
    """Whether ``func`` takes the keyword argument ``keyword``."""
    try:
        return keyword in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _accepts_tree_workers(func):
    """Whether ``func`` takes a ``tree_workers`` keyword (kNN estimators)."""
    return _accepts_keyword(func, 'tree_workers')


def _white_noise_log_likelihood(y, standardize=True):
    """Maximised log marginal likelihood of a GP without inputs.

    Without conditions the GP reduces to white noise with variance sigma^2;
    its log marginal likelihood is maximal at sigma^2 = mean(y^2), where it
    equals -T/2 (log(2 pi sigma^2) + 1). Used as the model selection score of
    an empty parent set, on the same scale as the GP scores with parents.
    """
    y = np.asarray(y, dtype=np.float64)
    if standardize:
        y = y - y.mean()
        std = y.std()
        if std > 0.:
            y = y / std
    sigma2 = max(np.mean(y**2), np.finfo(float).tiny)
    return -0.5 * len(y) * (np.log(2. * np.pi * sigma2) + 1.)




def _gamma_mom_pvalue(value, null_dist):
    """p-value of value under a three-parameter Gamma fitted to null_dist by
    the method of moments (Pearson type III).

    With the null's mean m, standard deviation s and skewness g, the fit is
    a = 4 / g^2, scale = s * g / 2, loc = m - a * scale. A null without right
    skew (g <= 1e-3) is fitted by a normal; degenerate moments (fewer than
    three samples, zero or non-finite spread or skewness) give the empirical
    p-value. The unconstrained three-parameter maximum-likelihood fit is not
    used: its likelihood is unbounded as loc -> min(null) with a < 1, and it
    can return large p-values for statistics far above every surrogate.
    """
    null_dist = np.asarray(null_dist, dtype=np.float64)
    n = len(null_dist)
    emp = float(np.sum(null_dist >= value) + 1) / (n + 1)
    if n < 3:
        return emp
    m = float(null_dist.mean())
    s = float(null_dist.std(ddof=1))
    if not np.isfinite(s) or s <= 0.:
        return emp
    g = float(stats.skew(null_dist, bias=False))
    if not np.isfinite(g):
        return emp
    if g <= 1e-3:
        return float(stats.norm.sf(value, loc=m, scale=s))
    a = 4. / g**2
    scale = s * g / 2.
    loc = m - a * scale
    return float(stats.gamma.sf(value, a, loc=loc, scale=scale))

MODEL_SELECTION_CRITERIA = ('aic', 'bic', 'corrected_aic')


def _information_criterion(minus_two_loglik, n_params, T, criterion='bic'):
    """Information criterion from -2 log-likelihood and the parameter count.

    Parameters
    ----------
    minus_two_loglik : float
        -2 times the maximised log-likelihood (additive constants that are
        the same for all candidate models may be dropped).
    n_params : int
        Number of free parameters of the model.
    T : int
        Sample size.
    criterion : {'aic', 'bic', 'corrected_aic'}
        AIC (Akaike), BIC (Schwarz) or small-sample corrected AIC (AICc).

    Returns
    -------
    score : float
        Lower is better. ``inf`` for a saturated model with
        T - n_params - 1 <= 0, whose likelihood is not meaningful.
    """
    if criterion not in MODEL_SELECTION_CRITERIA:
        raise ValueError("criterion must be one of %s, got %r"
                         % (str(MODEL_SELECTION_CRITERIA), criterion))
    k = float(n_params)
    # A model with T - k - 1 <= 0 is saturated (residual variance zero or
    # undetermined); its log-likelihood is meaningless and would win.
    if T - k - 1 <= 0:
        return np.inf
    if criterion == 'aic':
        return minus_two_loglik + 2. * k
    if criterion == 'bic':
        return minus_two_loglik + k * np.log(T)
    if criterion == 'corrected_aic':
        return minus_two_loglik + 2. * k + (2. * k**2 + 2. * k) / (T - k - 1)
    raise ValueError("criterion must be one of %s, got %r"
                     % (str(MODEL_SELECTION_CRITERIA), criterion))


def _discrete_minus_two_loglik(y, z=None, n_symbs=None):
    """-2 log-likelihood of the multinomial model p(y | z) and its number of
    free parameters, for discrete y and discrete conditions z.

    Parameters
    ----------
    y : array-like of shape (T,)
        Discrete target.
    z : array-like of shape (T, d) or None
        Discrete conditions.
    n_symbs : int, optional (default: None)
        Number of symbols of each variable. If None, the cardinalities are
        the numbers of distinct values in the data.

    Returns
    -------
    minus_two_loglik, n_params : float, int
        The number of parameters is (r - 1) * q with r the cardinality of y
        and q the product of the cardinalities of the conditions.
    """
    y = np.asarray(y).ravel()
    T = len(y)
    _, y_codes = np.unique(y, return_inverse=True)
    y_codes = y_codes.ravel()
    r_obs = int(y_codes.max()) + 1
    r = r_obs if n_symbs is None else max(int(n_symbs), r_obs)
    if z is None or np.size(z) == 0:
        z_codes = np.zeros(T, dtype=int)
        q = 1
    else:
        z = np.asarray(z).reshape(T, -1)
        _, z_codes = np.unique(z, axis=0, return_inverse=True)
        z_codes = z_codes.ravel()
        cards = [len(np.unique(z[:, i])) for i in range(z.shape[1])]
        if n_symbs is not None:
            cards = [max(int(n_symbs), c) for c in cards]
        q = int(np.prod(cards, dtype=float))
    n_z = np.bincount(z_codes)
    joint = z_codes * r_obs + y_codes
    n_zy = np.bincount(joint)
    nonzero = np.flatnonzero(n_zy)
    loglik = np.sum(n_zy[nonzero] * np.log(n_zy[nonzero]
                                           / n_z[nonzero // r_obs]))
    return -2. * loglik, (r - 1) * q


def _call_model_selection_criterion(cond_ind_test, j, parents, tau_max,
                                    criterion=None, cut_off=None):
    """Call cond_ind_test.get_model_selection_criterion, passing criterion
    and cut_off only if the test accepts them (user-defined tests may have
    the older signature)."""
    func = cond_ind_test.get_model_selection_criterion
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        params = {}
    var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    kwargs = {}
    if criterion is not None and ('criterion' in params or var_kw):
        kwargs['criterion'] = criterion
    if cut_off is not None and ('cut_off' in params or var_kw):
        kwargs['cut_off'] = cut_off
    return func(j, parents, tau_max, **kwargs)


@six.add_metaclass(abc.ABCMeta)
class CondIndTest():
    """Base class of conditional independence tests.

    Provides useful general functions for different independence tests such as
    shuffle significance testing and bootstrap confidence estimation. Also
    handles masked samples. Other test classes can inherit from this class.

    Parameters
    ----------
    seed : int, optional(default = 42)
        Seed for RandomState (default_rng)

    mask_type : str, optional (default = None)
        Must be in {None, 'y','x','z','xy','xz','yz','xyz'}
        Masking mode: Indicators for which variables in the dependence measure
        I(X; Y | Z) the samples should be masked. If None, the mask is not used. 
        Explained in tutorial on masking and missing values.

    significance : str, optional (default: 'analytic')
        Type of significance test to use. In this package 'analytic',
        'fixed_thres' and 'shuffle_test' are available.

    fixed_thres : float, optional (default: None)
        Deprecated. A value other than None raises a ValueError; use
        alpha_or_thres in run_test instead.

    sig_samples : int, optional (default: 500)
        Number of samples for shuffle significance test.

    sig_blocklength : int, optional (default: None)
        Block length for block-shuffle significance test. If None, the
        block length is determined from the decay of the autocovariance as
        explained in [1].

    confidence : str, optional (default: None)
        Specify type of confidence estimation. If None or False, no
        confidence interval is estimated and get_confidence returns None.
        'bootstrap' can be used with any test, for ParCorr also 'analytic' is
        implemented.

    conf_lev : float, optional (default: 0.9)
        Two-sided confidence interval.

    conf_samples : int, optional (default: 100)
        Number of samples for bootstrap.

    conf_blocklength : int, optional (default: None)
        Block length for block-bootstrap. If None, the block length is
        determined from the decay of the autocovariance as explained in [1].

    recycle_residuals : bool, optional (default: False)
        Specifies whether residuals should be stored. This may be faster, but
        can cost considerable memory.

    n_jobs : int, optional (default: 1)
        Number of parallel workers (joblib) for the block-shuffle and
        block-bootstrap loops. If -1 is given all processors are used.
        Results are independent of n_jobs for a fixed seed.

    verbosity : int, optional (default: 0)
        Level of verbosity.
    """
    @abc.abstractmethod
    def get_dependence_measure(self, array, xyz, data_type=None):
        """
        Abstract function that all concrete classes must instantiate.

        Parameters
        ----------
        array : array-like
            Data array with X, Y, Z in rows and observations in columns.
        xyz : array of ints
            XYZ identifier array of shape (dim,).
        data_type : array-like, optional (default: None)
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        """
        pass

    @abc.abstractproperty
    def measure(self):
        """
        Abstract property to store the type of independence test.
        """
        pass

    def __init__(self,
                 seed=42,
                 mask_type=None,
                 significance='analytic',
                 fixed_thres=None,
                 sig_samples=500,
                 sig_blocklength=None,
                 confidence=None,
                 conf_lev=0.9,
                 conf_samples=100,
                 conf_blocklength=None,
                 recycle_residuals=False,
                 n_jobs=1,
                 verbosity=0):
        # Set the dataframe to None for now, will be reset during pcmci call
        self.dataframe = None
        # Set the options
        self.random_state = np.random.default_rng(seed)
        self.significance = significance
        self.sig_samples = sig_samples
        # Number of parallel workers for the block-shuffle / block-bootstrap
        # resample loops (joblib). Default 1 = serial, which both preserves the
        # historical single-process behaviour and is the cooperative default
        # when this test runs INSIDE an already-parallel parent (e.g.
        # run_bootstrap_of's Parallel pool): the outer loop owns the core
        # budget, the inner resample loop stays serial -> no oversubscription.
        # Set to -1 (all cores) for a standalone test whose surrogate/bootstrap
        # loop is the bottleneck; when n_jobs != 1 each job pins inner BLAS
        # threads to 1 (threadpool_limits) so n_jobs * BLAS_threads does not
        # oversubscribe. Deterministic per-resample seeds make the result
        # reproducible for a fixed seed and independent of n_jobs.
        #
        # Subclasses that manage their own surrogate parallelization (CMIknn,
        # CMIknnMixed) set self.n_jobs BEFORE calling this constructor; do not
        # clobber that value -- only set the default when no subclass has.
        if not hasattr(self, 'n_jobs'):
            self.n_jobs = n_jobs
        self.sig_blocklength = sig_blocklength
        if fixed_thres is not None:
            raise ValueError("fixed_thres is replaced by providing alpha_or_thres in run_test")
        self.verbosity = verbosity
        self.cached_ci_results = {}
        self.ci_results = {}
        # If we recycle residuals, then set up a residual cache
        self.recycle_residuals = recycle_residuals
        if self.recycle_residuals:
            self.residuals = {}
        # If we use a mask, we cannot recycle residuals
        self.set_mask_type(mask_type)

        # Set the confidence type and details
        self.confidence = confidence
        self.conf_lev = conf_lev
        self.conf_samples = conf_samples
        self.conf_blocklength = conf_blocklength

        # Print information about the test
        if self.verbosity > 0:
            self.print_info()

    def set_mask_type(self, mask_type):
        """
        Setter for mask type to ensure that this option does not clash with
        recycle_residuals.

        Parameters
        ----------
        mask_type : str
            Must be in {None, 'y','x','z','xy','xz','yz','xyz'}
            Masking mode: Indicators for which variables in the dependence measure
            I(X; Y | Z) the samples should be masked. If None, the mask is not used. 
            Explained in tutorial on masking and missing values.
        """
        # Set the mask type
        self.mask_type = mask_type
        # Check if this clashes with residual recycling
        if self.mask_type is not None:
            if self.recycle_residuals is True:
                warnings.warn("Using a mask disables recycling residuals.")
            self.recycle_residuals = False
        # Check the mask type is keyed correctly
        self._check_mask_type()

    def print_info(self):
        """
        Print information about the conditional independence test parameters
        """
        info_str = "\n# Initialize conditional independence test\n\nParameters:"
        info_str += "\nindependence test = %s" % self.measure
        info_str += "\nsignificance = %s" % self.significance
        # Check if we are using a shuffle test
        if self.significance == 'shuffle_test':
            info_str += "\nsig_samples = %s" % self.sig_samples
            info_str += "\nsig_blocklength = %s" % self.sig_blocklength
        # # Check if we are using a fixed threshold
        # elif self.significance == 'fixed_thres':
        #     info_str += "\nfixed_thres = %s" % self.fixed_thres
        # Check if we have a confidence type
        if self.confidence:
            info_str += "\nconfidence = %s" % self.confidence
            info_str += "\nconf_lev = %s" % self.conf_lev
        # Check if this confidence type is bootstrapping
        if self.confidence == 'bootstrap':
            info_str += "\nconf_samples = %s" % self.conf_samples
            info_str += "\nconf_blocklength = %s" %self.conf_blocklength
        # Check if we use a non-trivial mask type
        if self.mask_type is not None:
            info_str += "\nmask_type = %s" % self.mask_type
        # Check if we are recycling residuals or not
        if self.recycle_residuals:
            info_str += "\nrecycle_residuals = %s" % self.recycle_residuals
        # Print the information string
        print(info_str)

    def _check_mask_type(self):
        """
        mask_type : str, optional (default = None)
            Must be in {None, 'y','x','z','xy','xz','yz','xyz'}
            Masking mode: Indicators for which variables in the dependence measure
            I(X; Y | Z) the samples should be masked. If None, the mask is not used. 
            Explained in tutorial on masking and missing values.
        """
        if self.mask_type is not None:
            mask_set = set(self.mask_type) - set(['x', 'y', 'z'])
            if mask_set:
                err_msg = "mask_type = %s," % self.mask_type + " but must be" +\
                          " a list containing 'x','y','z', or any combination"
                raise ValueError(err_msg)


    def get_analytic_confidence(self, value, df, conf_lev):
        """
        Base class assumption that this is not implemented.  Concrete classes
        should override when possible.

        Parameters
        ----------
        value : float
            Test statistic value.
        df : int
            Degrees of freedom.
        conf_lev : float
            Confidence level, e.g., 0.9.

        """
        raise NotImplementedError("Analytic confidence not"+\
                                  " implemented for %s" % self.measure)

    def get_model_selection_criterion(self, j, parents, tau_max=0,
                                      criterion='bic', cut_off='2xtau_max'):
        """Returns a model selection score of the parents of variable j.

        Used to optimise pc_alpha (lower is better). Base class: not
        implemented; concrete tests override it.

        Parameters
        ----------
        j : int
            Index of the target variable in the data array.
        parents : list
            List of form [(0, -1), (3, -2), ...] containing parents.
        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.
        criterion : {'bic', 'aic', 'corrected_aic'}, optional (default: 'bic')
            Information criterion for likelihood-based tests.
        cut_off : {'2xtau_max', 'max_lag', 'tau_max', 'max_lag_or_tau_max'}
            How many samples to cutoff at the beginning. See construct_array().

        """
        raise NotImplementedError("Model selection not"+\
                                  " implemented for %s" % self.measure)

    def get_analytic_significance(self, value, T, dim, xyz=None):
        """
        Base class assumption that this is not implemented.  Concrete classes
        should override when possible.

        Parameters
        ----------
        value : float
            Test statistic value.
        T : int
            Sample length.
        dim : int
            Dimensionality, i.e., number of features.
        xyz : array of ints, optional (default: None)
            XYZ identifier array of shape (dim,).

        """
        raise NotImplementedError("Analytic significance not"+\
                                  " implemented for %s" % self.measure)

    def get_shuffle_significance(self, array, xyz, value,
                                 data_type=None,
                                 return_null_dist=False):
        """
        Base class assumption that this is not implemented.  Concrete classes
        should override when possible.

        Parameters
        ----------
        array : array-like
            Data array with X, Y, Z in rows and observations in columns.
        xyz : array of ints
            XYZ identifier array of shape (dim,).
        value : float
            Value of the test statistic for the unshuffled data.
        data_type : array-like, optional (default: None)
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.
        return_null_dist : bool, optional (default: False)
            Whether to additionally return the null distribution.

        """
        raise NotImplementedError("Shuffle significance not"+\
                                  " implemented for %s" % self.measure)

    def _get_single_residuals(self, array, target_var,
                              standardize=True, return_means=False):
        """
        Base class assumption that this is not implemented.  Concrete classes
        should override when possible.
        """
        raise NotImplementedError("Residual calculation not"+\
                                  " implemented for %s" % self.measure)

    def set_dataframe(self, dataframe):
        """Initialize and check the dataframe.

        Parameters
        ----------
        dataframe : data object
            Set tigramite dataframe object. It must have the attributes
            dataframe.values yielding a numpy array of shape (observations T,
            variables N) and optionally a mask of the same shape and a missing
            values flag.

        """
        self.dataframe = dataframe
        if self.mask_type is not None:
            if dataframe.mask is None:
                raise ValueError("mask_type is not None, but no mask in dataframe.")
            dataframe._check_mask(dataframe.mask)

    def _keyfy(self, x, z):
        """Helper function to make lists unique."""
        return (tuple(set(x)), tuple(set(z)))

    def _get_model_selection_array(self, j, parents, tau_max=0,
                                   cut_off='2xtau_max'):
        """Array of target j (as dummy X and as Y) and its parents (Z), as
        used by get_model_selection_criterion."""
        if self.dataframe is None:
            raise ValueError("Call set_dataframe first when using CI test "
                             "outside causal discovery classes.")
        return self.dataframe.construct_array(X=[(j, 0)], Y=[(j, 0)],
                                              Z=parents,
                                              tau_max=tau_max,
                                              mask_type=self.mask_type,
                                              return_cleaned_xyz=False,
                                              do_checks=True,
                                              cut_off=cut_off,
                                              verbosity=self.verbosity)

    def _get_array(self, X, Y, Z, tau_max=0, cut_off='2xtau_max',
                   remove_constant_data=False,
                   verbosity=0):
        """Convenience wrapper around construct_array."""

        if self.measure in ['par_corr', 'par_corr_wls', 'robust_par_corr', 'regression_ci',
                            'gsquared', 'gp_dc']:
            if len(X) > 1 or len(Y) > 1:
                raise ValueError("X and Y for %s must be univariate." %
                                        self.measure)

        if self.dataframe is None:
            raise ValueError("Call set_dataframe first when using CI test outside causal discovery classes.")

        # Call the wrapped function
        array, xyz, XYZ, type_array = self.dataframe.construct_array(X=X, Y=Y, Z=Z,
                                              tau_max=tau_max,
                                              mask_type=self.mask_type,
                                              return_cleaned_xyz=True,
                                              do_checks=True,
                                              remove_overlaps=True,
                                              cut_off=cut_off,
                                              verbosity=verbosity)
        
        if remove_constant_data:
            # Constant rows: all values equal. (The computed standard
            # deviation of such a row is not always zero, e.g. 1e-17 for a
            # row of 0.1.)
            if array.shape[1] > 0:
                keep = ~(array == array[:, :1]).all(axis=1)
            else:
                keep = np.ones(len(array), dtype=bool)

            X, Y, Z = XYZ
            nonzero_XYZ = tuple(
                [node for node, kept in zip(nodes, keep[xyz == code]) if kept]
                for code, nodes in enumerate((X, Y, Z)))

            # Copies, as returned before by np.delete
            nonzero_array = array[keep]
            nonzero_xyz = xyz[keep]
            if type_array is not None:
                nonzero_type_array = type_array[keep]
            else:
                nonzero_type_array = None

            return array, xyz, XYZ, type_array, nonzero_array, nonzero_xyz, nonzero_XYZ, nonzero_type_array

        return array, xyz, XYZ, type_array

    
    def _get_array_hash(self, array, xyz, XYZ):
        """Helper function to get hash of array.

        For a CI test X _|_ Y | Z the order of variables within X or Y or Z 
        does not matter and also the order of X and Y can be swapped.
        Hence, to compare hashes of the whole array, we order accordingly
        to create a unique, order-independent hash. 

        Parameters
        ----------
        array : Data array of shape (dim, T)
            Data array.
        xyz : array
            Identifier array of shape (dim,) identifying which row in array
            corresponds to X, Y, and Z
        XYZ : list of tuples

        Returns
        -------
        combined_hash : str
            Hash that identifies uniquely an array of XYZ      
        """

        X, Y, Z = XYZ

        # First check whether CI result was already computed
        # by checking whether hash of (xyz, array) already exists
        # Individually sort X, Y, Z since for a CI test it does not matter
        # how they are arranged
        x_orderd = sorted(range(len(X)), key=X.__getitem__)
        arr_x = array[xyz==0][x_orderd]
        x_hash = sha1(np.ascontiguousarray(arr_x)).hexdigest()

        y_orderd = sorted(range(len(Y)), key=Y.__getitem__)
        arr_y = array[xyz==1][y_orderd]
        y_hash = sha1(np.ascontiguousarray(arr_y)).hexdigest()

        z_orderd = sorted(range(len(Z)), key=Z.__getitem__)
        arr_z = array[xyz==2][z_orderd]
        z_hash = sha1(np.ascontiguousarray(arr_z)).hexdigest()

        sorted_xy = sorted([x_hash, y_hash])
        combined_hash = (sorted_xy[0], sorted_xy[1], z_hash)
        return combined_hash


    def run_test(self, X, Y, Z=None, tau_max=0, cut_off='2xtau_max', alpha_or_thres=None):
        """Perform conditional independence test.

        Calls the dependence measure and significance test functions. The child
        classes must specify a function get_dependence_measure and either or
        both functions get_analytic_significance and  get_shuffle_significance.
        If recycle_residuals is True, also _get_single_residuals must be
        available.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index and tau the time lag.
        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.
        cut_off : {'2xtau_max', 'max_lag', 'max_lag_or_tau_max'}
            How many samples to cutoff at the beginning. The default is
            '2xtau_max', which guarantees that MCI tests are all conducted on
            the same samples. For modeling, 'max_lag_or_tau_max' can be used,
            which uses the maximum of tau_max and the conditions, which is
            useful to compare multiple models on the same sample.  Last,
            'max_lag' uses as many samples as possible.
        alpha_or_thres : float (optional)
            Significance level (if significance='analytic' or 'shuffle_test') or
            threshold (if significance='fixed_thres'). If given, run_test returns
            the test decision dependent=True/False.

        Returns
        -------
        val, pval, [dependent] : Tuple of floats and bool
            The test statistic value and the p-value. If alpha_or_thres is
            given, run_test also returns the test decision dependent=True/False.      
        """

        if self.significance == 'fixed_thres' and alpha_or_thres is None:
            raise ValueError("significance == 'fixed_thres' requires setting alpha_or_thres")

        # Within one causal discovery run (see pcmci_base.memoize_ci_tests),
        # repeated identical calls are answered before the array is constructed
        memo = getattr(self, '_run_test_memo', None)
        if memo is not None:
            memo_key = (tuple(X), tuple(Y), None if Z is None else tuple(Z),
                        tau_max, cut_off, alpha_or_thres)
            if memo_key in memo:
                val, pval, dependent = memo[memo_key]
                if self.verbosity > 1:
                    self._print_cond_ind_results(val=val, pval=pval, cached=True,
                                                 dependent=dependent, conf=None)
                if alpha_or_thres is None:
                    return val, pval
                return val, pval, dependent

        # Get the array to test on
        (array, xyz, XYZ, data_type, 
         nonzero_array, nonzero_xyz, nonzero_XYZ, nonzero_data_type) = self._get_array(
                                            X=X, Y=Y, Z=Z, tau_max=tau_max, cut_off=cut_off,
                                            remove_constant_data=True, verbosity=self.verbosity)
        X, Y, Z = XYZ
        nonzero_X, nonzero_Y, nonzero_Z = nonzero_XYZ

        # Record the dimensions
        # dim, T = array.shape

        # Ensure it is a valid array
        if np.any(np.isnan(array)):
            raise ValueError("nans in the array!")

        combined_hash = self._get_array_hash(array, xyz, XYZ)

        # Get test statistic value and p-value [cached if possible]
        if combined_hash in self.cached_ci_results.keys():
            cached = True
            val, pval = self.cached_ci_results[combined_hash]
        else:
            cached = False

            # If all X or all Y are constant, then return pval=1, val=0, dependent=False
            if len(nonzero_X) == 0 or len(nonzero_Y) == 0:
                val = 0.
                pval = None if self.significance == 'fixed_thres' else 1.
            else:
                # Get the dependence measure, recycling residuals if need be
                val = self._get_dependence_measure_recycle(nonzero_X, nonzero_Y, nonzero_Z, 
                                            nonzero_xyz, nonzero_array, nonzero_data_type)
                # Get the p-value (None if significance = 'fixed_thres').
                # With fewer than one degree of freedom (T - dim < 1) no test
                # is possible: the p-value is nan.
                dim, T = nonzero_array.shape
                if too_few_samples(T, dim):
                    pval = np.nan
                else:
                    pval = self._get_p_value(val=val, array=nonzero_array, xyz=nonzero_xyz, T=T, dim=dim,
                                             data_type=nonzero_data_type)
            self.cached_ci_results[combined_hash] = (val, pval)

        # Make test decision
        if len(nonzero_X) == 0 or len(nonzero_Y) == 0:
            dependent = False
            # also for significance='fixed_thres', where pval is None so far
            pval = 1.
        elif too_few_samples(nonzero_array.shape[1], nonzero_array.shape[0]):
            # Untestable: counts as independent
            note_untestable(X, Y, Z)
            pval = np.nan
            dependent = None if alpha_or_thres is None else False
        else: 
            if self.significance == 'fixed_thres':
                if val is not None and np.isnan(val):
                    note_nan_test(X, Y, Z)
                if self.two_sided:
                    dependent = np.abs(val) >= np.abs(alpha_or_thres)
                else:
                    dependent = val >= alpha_or_thres
                pval = 0. if dependent else 1.
            else:
                if pval is not None and np.isnan(pval):
                    note_nan_test(X, Y, Z)
                if alpha_or_thres is None:
                    dependent = None
                else:
                    dependent = pval <= alpha_or_thres
                
        # Saved here, but not currently used
        self.ci_results[(tuple(X), tuple(Y),tuple(Z))] = (val, pval, dependent)
        # Tests with nan results are not memoized: note_untestable and
        # note_nan_test above must record every repetition
        if memo is not None and not any(v is not None and np.isnan(v)
                                        for v in (val, pval)):
            memo[memo_key] = (val, pval, dependent)

        # Return the calculated value(s)
        if self.verbosity > 1:
            self._print_cond_ind_results(val=val, pval=pval, cached=cached, dependent=dependent,
                                         conf=None)                             

        if alpha_or_thres is None:
            return val, pval
        else:              
            return val, pval, dependent


    @staticmethod
    def _drop_constant_rows(array, xyz, data_type=None):
        """Removes the constant rows (variables) of an array of shape
        (dim, T).

        Returns the reduced array, xyz and data_type, and whether all rows
        of X (xyz == 0) or all rows of Y (xyz == 1) are constant.
        """
        if array.shape[1] == 0:
            return array, xyz, data_type, False
        keep = ~(array == array[:, :1]).all(axis=1)
        xy_constant = not keep[xyz == 0].any() or not keep[xyz == 1].any()
        if keep.all():
            return array, xyz, data_type, xy_constant
        return (array[keep], xyz[keep],
                None if data_type is None else data_type[keep], xy_constant)

    def run_test_raw(self, x, y, z=None, x_type=None, y_type=None, z_type=None, alpha_or_thres=None):
        """Perform conditional independence test directly on input arrays x, y, z.

        Calls the dependence measure and significance test functions. The child
        classes must specify a function get_dependence_measure and either or
        both functions get_analytic_significance and  get_shuffle_significance.

        Parameters
        ----------
        x, y, z : arrays
            x,y,z are of the form (samples, dimension).

        x_type, y_type, z_type : array-like
            data arrays of same shape as x, y and z respectively, which describe whether variables
            are continuous or discrete: 0s for continuous variables and
            1s for discrete variables

        alpha_or_thres : float (optional)
            Significance level (if significance='analytic' or 'shuffle_test') or
            threshold (if significance='fixed_thres'). If given, run_test returns
            the test decision dependent=True/False.

        Returns
        -------
        val, pval, [dependent] : Tuple of floats and bool
            The test statistic value and the p-value. If alpha_or_thres is
            given, run_test also returns the test decision dependent=True/False.
        """

        if np.ndim(x) != 2 or np.ndim(y) != 2:
            raise ValueError("x,y must be arrays of shape (samples, dimension)"
                             " where dimension can be 1.")

        if z is not None and np.ndim(z) != 2:
            raise ValueError("z must be array of shape (samples, dimension)"
                             " where dimension can be 1.")

        if x_type is not None or y_type is not None or z_type is not None:
            has_data_type = True
        else:
            has_data_type = False

        if x_type is None and has_data_type:
            x_type = np.zeros(x.shape, dtype='int')

        if y_type is None and has_data_type:
            y_type = np.zeros(y.shape, dtype='int')

        if z is None:
            # Get the array to test on
            array = np.vstack((x.T, y.T))
            if has_data_type:
                data_type = np.vstack((x_type.T, y_type.T))

            # xyz is the dimension indicator
            xyz = np.array([0 for i in range(x.shape[1])] +
                           [1 for i in range(y.shape[1])])

        else:
            # Get the array to test on
            array = np.vstack((x.T, y.T, z.T))
            if z_type is None and has_data_type:
                z_type = np.zeros(z.shape, dtype='int')

            if has_data_type:
                data_type = np.vstack((x_type.T, y_type.T, z_type.T))
            # xyz is the dimension indicator
            xyz = np.array([0 for i in range(x.shape[1])] +
                           [1 for i in range(y.shape[1])] +
                           [2 for i in range(z.shape[1])])
        
        if self.significance == 'fixed_thres' and alpha_or_thres is None:
            raise ValueError("significance == 'fixed_thres' requires setting alpha_or_thres")

        # Ensure it is a valid array
        if np.isnan(array).sum() != 0:
            raise ValueError("nans in the array!")
        # Constant variables are treated as in run_test: they are left out,
        # and if all of X or all of Y is constant, the result is val=0,
        # pval=1, dependent=False.
        array, xyz, data_type, xy_constant = self._drop_constant_rows(
            array, xyz, data_type if has_data_type else None)
        if xy_constant:
            if alpha_or_thres is None:
                return 0., 1.
            return 0., 1., False
        # Record the dimensions
        dim, T = array.shape
        # Get the dependence measure
        if has_data_type:
            val = self.get_dependence_measure(array, xyz, data_type=data_type)
        else:
            val = self.get_dependence_measure(array, xyz)


        # Get the p-value (returns None if significance='fixed_thres')
        if too_few_samples(T, dim):
            # Fewer than one degree of freedom: no test possible
            _warn('TG104', stacklevel=2)
            pval = np.nan
        elif has_data_type:
            pval = self._get_p_value(val=val, array=array, xyz=xyz,
                    T=T, dim=dim, data_type=data_type)
        else:
            pval = self._get_p_value(val=val, array=array, xyz=xyz,
                    T=T, dim=dim)

        # Make test decision
        if too_few_samples(T, dim):
            dependent = None if alpha_or_thres is None else False
        elif self.significance == 'fixed_thres':
            if self.two_sided:
                dependent = np.abs(val) >= np.abs(alpha_or_thres)
            else:
                dependent = val >= alpha_or_thres
            pval = 0. if dependent else 1.
        else:
            if alpha_or_thres is None:
                dependent = None
            else:
                dependent = pval <= alpha_or_thres

        # Return the value and the pvalue
        if alpha_or_thres is None:
            return val, pval
        else:              
            return val, pval, dependent

    def get_dependence_measure_raw(self, x, y, z=None, x_type=None, y_type=None, z_type=None):
        """Return test statistic directly on input arrays x, y, z.

        Calls the dependence measure function. The child classes must specify
        a function get_dependence_measure.

        Parameters
        ----------
        x, y, z : arrays
            x,y,z are of the form (samples, dimension).

        x_type, y_type, z_type : array-like
            data arrays of same shape as x, y and z respectively, which describe whether variables
            are continuous or discrete: 0s for continuous variables and
            1s for discrete variables

        Returns
        -------
        val : float
            The test statistic value.
        """

        if np.ndim(x) != 2 or np.ndim(y) != 2:
            raise ValueError("x,y must be arrays of shape (samples, dimension)"
                             " where dimension can be 1.")

        if z is not None and np.ndim(z) != 2:
            raise ValueError("z must be array of shape (samples, dimension)"
                             " where dimension can be 1.")

        if x_type is not None or y_type is not None or z_type is not None:
            has_data_type = True
        else:
            has_data_type = False

        if x_type is None and has_data_type:
            x_type = np.zeros(x.shape, dtype='int')

        if y_type is None and has_data_type:
            y_type = np.zeros(y.shape, dtype='int')

        if z is None:
            # Get the array to test on
            array = np.vstack((x.T, y.T))
            if has_data_type:
                data_type = np.vstack((x_type.T, y_type.T))

            # xyz is the dimension indicator
            xyz = np.array([0 for i in range(x.shape[1])] +
                           [1 for i in range(y.shape[1])])

        else:
            # Get the array to test on
            array = np.vstack((x.T, y.T, z.T))
            if z_type is None and has_data_type:
                z_type = np.zeros(z.shape, dtype='int')

            if has_data_type:
                data_type = np.vstack((x_type.T, y_type.T, z_type.T))
            # xyz is the dimension indicator
            xyz = np.array([0 for i in range(x.shape[1])] +
                           [1 for i in range(y.shape[1])] +
                           [2 for i in range(z.shape[1])])
        
        # Ensure it is a valid array
        if np.isnan(array).sum() != 0:
            raise ValueError("nans in the array!")
        # Constant variables are treated as in run_test (see run_test_raw)
        array, xyz, data_type, xy_constant = self._drop_constant_rows(
            array, xyz, data_type if has_data_type else None)
        if xy_constant:
            return 0.
        # Get the dependence measure
        if has_data_type:
            val = self.get_dependence_measure(array, xyz, data_type=data_type)
        else:
            val = self.get_dependence_measure(array, xyz)
              
        return val

    def _get_dependence_measure_recycle(self, X, Y, Z, xyz, array, data_type=None):
        """Get the dependence_measure, optionally recycling residuals

        If self.recycle_residuals is True, also _get_single_residuals must be
        available.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index and tau the time lag.

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        array : array
            Data array of shape (dim, T)

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        Returns
        -------
        val : float
            Test statistic
        """
        # Check if we are recycling residuals
        if self.recycle_residuals:
            # Get or calculate the cached residuals
            x_resid = self._get_cached_residuals(X, Z, array, 0)
            y_resid = self._get_cached_residuals(Y, Z, array, 1)
            # Make a new residual array
            array_resid = np.array([x_resid, y_resid])
            xyz_resid = np.array([0, 1])
            # Return the dependence measure
            # data type can only be continuous in this case
            return self.get_dependence_measure(array_resid, xyz_resid)

        # If not, return the dependence measure on the array and xyz
        if data_type is not None:
            return self.get_dependence_measure(array, xyz, 
                                        data_type=data_type)
        else:
            return self.get_dependence_measure(array, xyz)

    def _get_cached_residuals(self, x_nodes, z_nodes, array, target_var):
        """
        Retrieve or calculate the cached residuals for the given node sets.

        Parameters
        ----------
        x_nodes : list of tuples
            List of nodes, X or Y normally. Used to key the residual cache
            during lookup

        z_nodes : list of tuples
            List of nodes, Z normally

        array : array
            Data array of shape (dim, T)

        target_var : int
            Key to differentiate X from Y.
            x_nodes == X => 0, x_nodes == Y => 1

        Returns
        -------
        x_resid : array
            Residuals calculated by _get_single_residual
        """
        # Check if we have calculated these residuals
        if self._keyfy(x_nodes, z_nodes) in list(self.residuals):
            x_resid = self.residuals[self._keyfy(x_nodes, z_nodes)]
        # If not, calculate the residuals
        else:
            x_resid = self._get_single_residuals(array, target_var=target_var)
            if z_nodes:
                self.residuals[self._keyfy(x_nodes, z_nodes)] = x_resid
        # Return these residuals
        return x_resid

    def _get_p_value(self, val, array, xyz, T, dim,
                         data_type=None,
                         sig_override=None):
        """
        Returns the p-value from whichever significance function is specified
        for this test. If an override is used, then it will call a different
        function than specified by self.significance

        Parameters
        ----------
        val : float
            Test statistic value.

        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        T : int
            Sample length

        dim : int
            Dimensionality, ie, number of features.

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        sig_override : string
            Must be in 'analytic', 'shuffle_test', 'fixed_thres'

        Returns
        -------
        pval : float or numpy.nan
            P-value.
        """
        # Defaults to the self.significance member value
        use_sig = self.significance
        if sig_override is not None:
            use_sig = sig_override
        # Check if we are using the analytic significance
        if use_sig == 'analytic':
            pval = self.get_analytic_significance(value=val, T=T, dim=dim, xyz=xyz)
        # Check if we are using the shuffle significance
        elif use_sig == 'shuffle_test':
            pval = self.get_shuffle_significance(array=array,
                                                 xyz=xyz,
                                                 value=val,
                                                 data_type=data_type)
        # Check if we are using the fixed_thres significance
        elif use_sig == 'fixed_thres':
            # Determined outside then
            pval = None
            # if self.two_sided:
            #     dependent = np.abs(val) >= np.abs(alpha_or_thres)
            # else:
            #     dependent = val >= alpha_or_thres
            # pval = 0. if dependent else 1.
            # # pval = self.get_fixed_thres_significance(
            # #         value=val,
            # #         fixed_thres=self.fixed_thres)
        else:
            raise ValueError("%s not known." % self.significance)

        # # Return the calculated value(s)
        # if alpha_or_thres is not None:
        #     if use_sig != 'fixed_thres': 
        #         dependent = pval <= alpha_or_thres 
        #     return pval, dependent 
        # else:
        return pval

    def get_measure(self, X, Y, Z=None, tau_max=0, 
                    data_type=None):
        """Estimate dependence measure.

        Calls the dependence measure function. The child classes must specify
        a function get_dependence_measure.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index and tau the time lag.

        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.


        Returns
        -------
        val : float
            The test statistic value.

        """

        # Get the array to test on
        (array, xyz, XYZ, data_type, 
         nonzero_array, nonzero_xyz, nonzero_XYZ, nonzero_data_type) = self._get_array(
                                            X=X, Y=Y, Z=Z, tau_max=tau_max,
                                            remove_constant_data=True, 
                                            verbosity=self.verbosity)
        X, Y, Z = XYZ
        nonzero_X, nonzero_Y, nonzero_Z = nonzero_XYZ

        # Record the dimensions
        # dim, T = array.shape

        # Ensure it is a valid array
        if np.any(np.isnan(array)):
            raise ValueError("nans in the array!")

        # If all X or all Y are constant, then return val=0
        if len(nonzero_X) == 0 or len(nonzero_Y) == 0:
            val = 0.
        else:
            # Get the dependence measure, recycling residuals if need be
            val = self._get_dependence_measure_recycle(nonzero_X, nonzero_Y, nonzero_Z, 
                                        nonzero_xyz, nonzero_array, nonzero_data_type)
          
        return val

    def get_confidence(self, X, Y, Z=None, tau_max=0,
                       data_type=None):
        """Perform confidence interval estimation.

        Calls the dependence measure and confidence test functions. The child
        classes can specify a function get_dependence_measure and
        get_analytic_confidence or get_bootstrap_confidence. If confidence is
        None or False, None is returned.

        Parameters
        ----------
        X, Y, Z : list of tuples
            X,Y,Z are of the form [(var, -tau)], where var specifies the
            variable index and tau the time lag.

        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        Returns
        -------
        (conf_lower, conf_upper) : Tuple of floats
            Lower and upper confidence bound of confidence interval.
        """
        # Check if a confidence type has been defined
        if self.confidence:
            # Ensure the confidence level given makes sense
            if self.conf_lev < .5 or self.conf_lev >= 1.:
                raise ValueError("conf_lev = %.2f, " % self.conf_lev +
                                 "but must be between 0.5 and 1")
            half_conf = self.conf_samples * (1. - self.conf_lev)/2.
            if self.confidence == 'bootstrap' and  half_conf < 1.:
                raise ValueError("conf_samples*(1.-conf_lev)/2 is %.2f"
                                 % half_conf + ", must be >> 1")

        if self.confidence:
            # Make and check the array
            array, xyz, _, data_type = self._get_array(X=X, Y=Y, Z=Z, tau_max=tau_max,
                                            remove_constant_data=False, verbosity=0)
            dim, T = array.shape
            if np.isnan(array).sum() != 0:
                raise ValueError("nans in the array!")

            # Check if we are using analytic confidence or bootstrapping it
            if self.confidence == 'analytic':
                val = self.get_dependence_measure(array, xyz)
                (conf_lower, conf_upper) = \
                        self.get_analytic_confidence(df=T-dim,
                                                     value=val,
                                                     conf_lev=self.conf_lev)
            elif self.confidence == 'bootstrap':
                # Overwrite analytic values
                (conf_lower, conf_upper) = \
                        self.get_bootstrap_confidence(
                            array, xyz,
                            conf_samples=self.conf_samples,
                            conf_blocklength=self.conf_blocklength,
                            conf_lev=self.conf_lev, verbosity=self.verbosity)
            else:
                raise ValueError("%s confidence estimation not implemented"
                                 % self.confidence)
        else:
            return None

        # Cache the confidence interval
        self.conf = (conf_lower, conf_upper)
        # Return the confidence interval
        return (conf_lower, conf_upper)

    def _print_cond_ind_results(self, val, pval=None, cached=None, dependent=None, conf=None):
        """Print results from conditional independence test.

        Parameters
        ----------
        val : float
            Test statistic value.

        pval : float, optional (default: None)
            p-value

        cached : bool, optional (default: None)
            Whether the result was taken from the cache.

        dependent : bool
            Test decision.

        conf : tuple of floats, optional (default: None)
            Confidence bounds.
        """
        printstr = "        val = % .3f" % (val)      
        if pval is not None:
            printstr += " | pval = %.5f" % (pval)
        if dependent is not None:
            printstr += " | dependent = %s" % (dependent)
        if conf is not None:
            printstr += " | conf bounds = (%.3f, %.3f)" % (
                conf[0], conf[1])
        if cached is not None:
            printstr += " %s" % ({0:"", 1:"[cached]"}[cached])

        print(printstr)

    def _effective_resample_n_jobs(self, n_samples, T):
        """Effective job count for a resample loop (shuffle / bootstrap).

        Returns 1 (serial) when parallelization is disabled (``n_jobs == 1``)
        or the work is too small to amortize the joblib dispatch overhead. This
        is the single place that decides serial-vs-parallel; both branches use
        the same deterministic per-resample seeds, so the result is identical
        regardless of the value returned here.
        """
        if getattr(self, 'n_jobs', 1) == 1:
            return 1
        if n_samples < 10 or T < 50:
            return 1
        return self.n_jobs

    def _call_dependence_pinned(self, dependence_measure, array, xyz,
                                limit_threads, rng=None):
        """Call ``dependence_measure(array, xyz)``, pinning inner parallelism to
        a single thread when ``limit_threads`` (the parallel-resample path).

        ``rng`` is the random generator of the resample. It is passed on to
        estimators with an ``rng`` keyword (kNN estimators, which add noise to
        break ties), so that their result depends only on the seed of the
        resample and not on ``self.random_state``, whose state differs between
        the serial and the parallel path.

        Two inner pools can oversubscribe under an outer joblib loop: (1) BLAS /
        OpenMP, capped here via ``threadpool_limits(1)``; (2) scipy cKDTree
        ``workers`` (kNN estimators), which threadpoolctl does NOT control, so
        we pass ``tree_workers=1`` to estimators that accept it. Estimators
        without that keyword (ParCorr family, GPDC, ...) are BLAS-bound and are
        called plainly -- the BLAS cap already handles their cooperation.
        """
        kwargs = {}
        if rng is not None and _accepts_keyword(dependence_measure, 'rng'):
            kwargs['rng'] = rng
        if not limit_threads:
            return dependence_measure(array, xyz, **kwargs)
        with _threadpool_limits(limits=1):
            if _accepts_tree_workers(dependence_measure):
                kwargs['tree_workers'] = 1
            return dependence_measure(array, xyz, **kwargs)

    def _compute_bootstrap_sample(self, seed, array, xyz, dependence_measure,
                                  dim, T, conf_blocklength, n_blks,
                                  limit_threads=False):
        """One block-bootstrap resample statistic with a deterministic RNG.

        ``limit_threads`` pins inner BLAS / cKDTree parallelism to 1 (the
        cooperative path used inside a parallel resample job) so the outer
        joblib pool and inner thread pools do not oversubscribe.
        """
        rng = np.random.default_rng(seed)
        blk_strt = rng.integers(0, T - conf_blocklength + 1, n_blks)
        array_bootstrap = np.zeros((dim, n_blks * conf_blocklength),
                                   dtype=array.dtype)
        for i in range(conf_blocklength):
            array_bootstrap[:, i::conf_blocklength] = array[:, blk_strt + i]
        array_bootstrap = array_bootstrap[:, :T]
        return self._call_dependence_pinned(
            dependence_measure, array_bootstrap, xyz, limit_threads, rng=rng)

    def get_bootstrap_confidence(self, array, xyz, dependence_measure=None,
                                 conf_samples=100, conf_blocklength=None,
                                 conf_lev=.95, 
                                 data_type=None,
                                 verbosity=0):
        """Perform bootstrap confidence interval estimation.

        With conf_blocklength > 1 or None a block-bootstrap is performed.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        dependence_measure : function (default = self.get_dependence_measure)
            Dependence measure function must be of form
            dependence_measure(array, xyz) and return a numeric value

        conf_lev : float, optional (default: 0.95)
            Two-sided confidence interval.

        conf_samples : int, optional (default: 100)
            Number of samples for bootstrap.

        conf_blocklength : int, optional (default: None)
            Block length for block-bootstrap. If None, the block length is
            determined from the decay of the autocovariance as explained in
            [1].

        data_type : array-like
            Binary data array of same shape as array which describes whether
            individual samples in a variable (or all samples) are continuous
            or discrete: 0s for continuous variables and 1s for discrete variables.

        verbosity : int, optional (default: 0)
            Level of verbosity.

        Returns
        -------
        (conf_lower, conf_upper) : Tuple of floats
            Lower and upper confidence bound of confidence interval.
        """

        # Check if a dependence measure is provided or if to use default
        if not dependence_measure:
            dependence_measure = self.get_dependence_measure

        # confidence interval is two-sided
        c_int = 1. - (1. - conf_lev)/2.
        dim, T = array.shape

        # If no block length is given, determine the optimal block length.
        # This has a maximum of 10% of the time sample length
        if conf_blocklength is None:
            conf_blocklength = \
                    self._get_block_length(array, xyz, mode='confidence')
        # Determine the number of blocks total, rounding up for non-integer
        # amounts
        n_blks = int(math.ceil(float(T)/conf_blocklength))

        # Print some information
        if verbosity > 2:
            print("            block_bootstrap confidence intervals"
                  " with block-length = %d ..." % conf_blocklength)

        # Generate the block bootstrapped distribution. Deterministic per-sample
        # seeds (drawn from self.random_state) make the result reproducible and
        # independent of n_jobs; the parallel path pins inner BLAS threads to 1.
        effective_n_jobs = self._effective_resample_n_jobs(conf_samples, T)
        seeds = self.random_state.integers(
            0, np.iinfo(np.int32).max, size=conf_samples)

        if effective_n_jobs == 1:
            bootdist = np.array([
                self._compute_bootstrap_sample(
                    seed, array, xyz, dependence_measure, dim, T,
                    conf_blocklength, n_blks, limit_threads=False)
                for seed in seeds])
        else:
            bootdist = np.array(Parallel(n_jobs=effective_n_jobs)(
                delayed(self._compute_bootstrap_sample)(
                    seed, array, xyz, dependence_measure, dim, T,
                    conf_blocklength, n_blks, limit_threads=True)
                for seed in seeds))

        # Sort and get quantile
        bootdist.sort()
        conf_lower = bootdist[int((1. - c_int) * conf_samples)]
        conf_upper = bootdist[int(c_int * conf_samples)]
        # Return the confidence limits as a tuple
        return (conf_lower, conf_upper)

    def _get_acf(self, series, max_lag=None):
        """Returns autocorrelation function.

        Parameters
        ----------
        series : 1D-array
            data series to compute autocorrelation from

        max_lag : int, optional (default: None)
            maximum lag for autocorrelation function. If None is passed, 10% of
            the data series length is used, but at least 5.

        Returns
        -------
        autocorr : array of shape (max_lag + 1,)
            Autocorrelation function.
        """
        return get_acf(series, max_lag=max_lag)

    def _get_block_length(self, array, xyz, mode):
        """Returns optimal block length for significance and confidence tests.

        Determine block length using approach in Mader (2013) [Eq. (6)] which
        improves the method of Peifer (2005) with non-overlapping blocks. In
        case of multidimensional X, the max is used. Further details in [1].
        Two modes are available. For mode='significance', only the indices
        corresponding to X are shuffled in array. For mode='confidence' all
        variables are jointly shuffled. If the autocorrelation curve fit fails
        for a variable, that variable is skipped. The block length is limited
        to between 1 and 10% of T.

        Mader et al., Journal of Neuroscience Methods,
        Volume 219, Issue 2, 15 October 2013, Pages 285-291

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        mode : str
            Which mode to use.

        Returns
        -------
        block_len : int
            Optimal block length.
        """
        return get_block_length(array, xyz, mode)

    def _get_shuffle_dist(self, array, xyz, dependence_measure,
                          sig_samples, sig_blocklength=None,
                          verbosity=0):
        """Returns shuffle distribution of test statistic.

        The rows in array corresponding to the X-variable are shuffled using
        a block-shuffle approach.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        dependence_measure : object
            Dependence measure function must be of form
            dependence_measure(array, xyz) and return a numeric value

        sig_samples : int
            Number of samples for shuffle significance test.

        sig_blocklength : int, optional (default: None)
            Block length for block-shuffle significance test. If None, the
            block length is determined from the decay of the autocovariance as
            explained in [1].

        verbosity : int, optional (default: 0)
            Level of verbosity.

        Returns
        -------
        null_dist : array of shape (sig_samples,)
            Contains the test statistic values estimated from the
            shuffled arrays.
        """

        dim, T = array.shape

        x_indices = np.where(xyz == 0)[0]
        dim_x = len(x_indices)

        if sig_blocklength is None:
            sig_blocklength = self._get_block_length(array, xyz,
                                                     mode='significance')

        n_blks = int(math.floor(float(T)/sig_blocklength))
        # print 'n_blks ', n_blks
        if verbosity > 2:
            print("            Significance test with block-length = %d "
                  "..." % (sig_blocklength))

        block_starts = np.arange(0, T - sig_blocklength + 1, sig_blocklength)

        # Dividing the array up into n_blks of length sig_blocklength may
        # leave a tail. This tail is later randomly inserted
        tail = array[x_indices, n_blks*sig_blocklength:]

        # Deterministic per-surrogate seeds (drawn from self.random_state) make
        # the null distribution reproducible and independent of n_jobs; the
        # parallel path pins inner BLAS threads to 1 to avoid oversubscription.
        effective_n_jobs = self._effective_resample_n_jobs(sig_samples, T)
        seeds = self.random_state.integers(
            0, np.iinfo(np.int32).max, size=sig_samples)

        if effective_n_jobs == 1:
            null_dist = np.array([
                self._compute_shuffle_surrogate(
                    seed, array, xyz, dependence_measure, x_indices, dim_x,
                    sig_blocklength, n_blks, block_starts, tail,
                    limit_threads=False)
                for seed in seeds])
        else:
            null_dist = np.array(Parallel(n_jobs=effective_n_jobs)(
                delayed(self._compute_shuffle_surrogate)(
                    seed, array, xyz, dependence_measure, x_indices, dim_x,
                    sig_blocklength, n_blks, block_starts, tail,
                    limit_threads=True)
                for seed in seeds))

        return null_dist

    def _compute_shuffle_surrogate(self, seed, array, xyz, dependence_measure,
                                   x_indices, dim_x, sig_blocklength, n_blks,
                                   block_starts, tail, limit_threads=False):
        """One block-shuffle surrogate statistic with a deterministic RNG.

        ``limit_threads`` pins inner BLAS threads to 1 (the cooperative path
        used in the parallel surrogate loop) so the outer joblib pool and inner
        linear-algebra threads do not oversubscribe.
        """
        rng = np.random.default_rng(seed)
        array_shuffled = np.copy(array)
        blk_starts = rng.permutation(block_starts)[:n_blks]

        x_shuffled = np.zeros((dim_x, n_blks * sig_blocklength),
                              dtype=array.dtype)
        for i, index in enumerate(x_indices):
            for blk in range(sig_blocklength):
                x_shuffled[i, blk::sig_blocklength] = \
                    array[index, blk_starts + blk]

        # Insert tail randomly somewhere
        if tail.shape[1] > 0:
            insert_tail_at = rng.choice(block_starts)
            x_shuffled = np.insert(x_shuffled, insert_tail_at, tail.T, axis=1)

        for i, index in enumerate(x_indices):
            array_shuffled[index] = x_shuffled[i]

        return self._call_dependence_pinned(
            dependence_measure, array_shuffled, xyz, limit_threads, rng=rng)

    def get_fixed_thres_significance(self, value, fixed_thres):
        """DEPRECATED Returns significance for thresholding test.

        Parameters
        ----------
        value : float
            Not used.
        fixed_thres : float
            Not used.

        """
        raise ValueError("fixed_thres is replaced by alpha_or_thres in run_test.")
        # if np.abs(value) < np.abs(fixed_thres):
        #     pval = 1.
        # else:
        #     pval = 0.

        # return pval

    def _trafo2uniform(self, x):
        """Transforms input array to uniform marginals.

        Assumes x.shape = (dim, T)

        Parameters
        ----------
        x : array-like
            Input array.

        Returns
        -------
        u : array-like
            array with uniform marginals.
        """

        def trafo(xi):
            xisorted = np.sort(xi)
            yi = np.linspace(1. / len(xi), 1, len(xi))
            return np.interp(xi, xisorted, yi)

        if np.ndim(x) == 1:
            u = trafo(x)
        else:
            u = np.empty(x.shape)
            for i in range(x.shape[0]):
                u[i] = trafo(x[i])
        return u
