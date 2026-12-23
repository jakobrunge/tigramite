"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
from scipy import stats
import numpy as np
import sys
import warnings

from .independence_tests_base import CondIndTest, _information_criterion
from tigramite._too_few_samples import (ill_conditioned_regression,
                                         note_rounding)

def _regression_residuals(array, y_rows, z_rows, standardize=True,
                          verbosity=0, vector=False):
    """Residuals of the OLS regression of the rows y_rows of array on the
    rows z_rows (shared by ParCorr, RobustParCorr and ParCorrMult).

    Parameters
    ----------
    array : array-like
        Data array with variables in rows and observations in columns. It is
        standardized in place if standardize is True.
    y_rows : list of int
        Rows to regress on the conditions.
    z_rows : list of int
        Rows of the conditions (may be empty).
    standardize : bool, optional (default: True)
        Whether to standardize all rows of array first.
    verbosity : int, optional (default: 0)
        Warn about constant rows if larger than 0.
    vector : bool, optional (default: False)
        For a single row in y_rows: regress it as a vector and return arrays
        of shape (T,). This is the computation of ParCorr; the matrix form of
        ParCorrMult can differ in the last digits for float32 data.

    Returns
    -------
    resid, mean : arrays of shape (len(y_rows), T), or (T,) with vector;
        mean is None without Z
        Residuals and estimated regression line.
    """
    dim, T = array.shape
    if array.dtype.kind != 'f':
        # integer data cannot be standardized in place
        array = array.astype('float64')
    if standardize:
        array -= array.mean(axis=1).reshape(dim, 1)
        std = array.std(axis=1)
        for i in range(dim):
            if std[i] != 0.:
                array[i] /= std[i]
        if np.any(std == 0.) and verbosity > 0:
            warnings.warn("Possibly constant array!")

    if vector:
        y = array[y_rows[0], :]
    else:
        y = array[y_rows, :].T.copy()
    if len(z_rows) > 0:
        z = array[z_rows, :].T.copy()
        beta_hat, _, _, sing = np.linalg.lstsq(z, y, rcond=None)
        mean = np.dot(z, beta_hat)
        resid = y - mean
        if ill_conditioned_regression(sing, y, beta_hat, resid, z.shape):
            note_rounding()
    else:
        resid, mean = y, None
    if vector:
        return resid, mean
    return resid.T.copy(), None if mean is None else mean.T.copy()


class ParCorr(CondIndTest):
    r"""Partial correlation test.

    Partial correlation is estimated through linear ordinary least squares (OLS)
    regression and a test for non-zero linear Pearson correlation on the
    residuals.

    Notes
    -----
    To test :math:`X \perp Y | Z`, first :math:`Z` is regressed out from
    :math:`X` and :math:`Y` assuming the  model

    .. math::  X & =  Z \beta_X + \epsilon_{X} \\
        Y & =  Z \beta_Y + \epsilon_{Y}

    using OLS regression. Then the dependency of the residuals is tested with
    the Pearson correlation test.

    .. math::  \rho\left(r_X, r_Y\right)

    For the ``significance='analytic'`` Student's-*t* distribution with
    :math:`T-D_Z-2` degrees of freedom is implemented.

    Assumes one-dimensional X, Y. Use ParCorrMult for multivariate X, Y.


    Parameters
    ----------
    **kwargs :
        Arguments passed on to Parent class CondIndTest.
    """
    # documentation
    @property
    def measure(self):
        """
        Concrete property to return the measure of the independence test
        """
        return self._measure

    def __init__(self, **kwargs):
        self._measure = 'par_corr'
        self.two_sided = True
        self.residual_based = True

        CondIndTest.__init__(self, **kwargs)

    def _get_single_residuals(self, array, target_var,
                              standardize=True,
                              return_means=False):
        """Returns residuals of linear multiple regression.

        Performs an OLS regression of the variable indexed by target_var on the
        conditions Z. Here array is assumed to contain X and Y as the first two
        rows with the remaining rows (if present) containing the conditions Z.
        Optionally returns the estimated regression line.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns

        target_var : {0, 1}
            Variable to regress out conditions from.

        standardize : bool, optional (default: True)
            Whether to standardize the array beforehand. Must be used for
            partial correlation.

        return_means : bool, optional (default: False)
            Whether to return the estimated regression line.

        Returns
        -------
        resid [, mean] : array-like
            The residual of the regression and optionally the estimated line.
        """
        dim = array.shape[0]
        resid, mean = _regression_residuals(
            array, [target_var], list(range(2, dim)),
            standardize=standardize, verbosity=self.verbosity, vector=True)
        if return_means:
            return (resid, mean)
        return resid

    def get_dependence_measure(self, array, xyz, data_type=None):
        """Return partial correlation.

        Estimated as the Pearson correlation of the residuals of a linear
        OLS regression.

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

        Returns
        -------
        val : float
            Partial correlation coefficient.
        """

        x_vals = self._get_single_residuals(array, target_var=0)
        y_vals = self._get_single_residuals(array, target_var=1)
        if not (np.isfinite(x_vals).all() and np.isfinite(y_vals).all()):
            # Infinite values in the data (warning TG102). Newer SciPy
            # versions return nan here, older ones raise an error.
            return np.nan
        val, _ = stats.pearsonr(x_vals, y_vals)
        return val

    def get_shuffle_significance(self, array, xyz, value,
                                 return_null_dist=False,
                                 data_type=None):
        """Returns p-value for shuffle significance test.

        For residual-based test statistics only the residuals are shuffled.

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

        x_vals = self._get_single_residuals(array, target_var=0)
        y_vals = self._get_single_residuals(array, target_var=1)
        array_resid = np.array([x_vals, y_vals])
        xyz_resid = np.array([0, 1])

        null_dist = self._get_shuffle_dist(array_resid, xyz_resid,
                                           self.get_dependence_measure,
                                           sig_samples=self.sig_samples,
                                           sig_blocklength=self.sig_blocklength,
                                           verbosity=self.verbosity)

        # pval = (null_dist >= np.abs(value)).mean()
        pval = float(np.sum(np.abs(null_dist) >= np.abs(value)) + 1) / (self.sig_samples + 1)

        # # Adjust p-value for two-sided measures
        # if pval < 1.:
        #     pval *= 2.

        if return_null_dist:
            return pval, null_dist
        return pval

    def get_analytic_significance(self, value, T, dim, xyz):
        """Returns analytic p-value from Student's t-test for the Pearson
        correlation coefficient.

        Assumes two-sided correlation. If the degrees of freedom are less than
        1, numpy.nan is returned.

        Parameters
        ----------
        value : float
            Test statistic value.

        T : int
            Sample length

        dim : int
            Dimensionality, ie, number of features.

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        Returns
        -------
        pval : float or numpy.nan
            P-value.
        """
        # Get the number of degrees of freedom
        deg_f = T - dim

        if deg_f < 1:
            pval = np.nan
        elif abs(abs(value) - 1.0) <= sys.float_info.min:
            pval = 0.0
        else:
            trafo_val = value * np.sqrt(deg_f/(1. - value*value))
            # Two sided significance level
            pval = stats.t.sf(np.abs(trafo_val), deg_f) * 2

        return pval

    def get_analytic_confidence(self, value, df, conf_lev):
        """Returns analytic confidence interval for correlation coefficient.

        Based on the Fisher z-transformation: the inverse hyperbolic tangent
        of the (partial) correlation is approximately normally distributed
        around that of the true value with standard deviation
        1/sqrt(df - 1), where df = T - dim are the degrees of freedom of the
        test (df - 1 = T - k - 3 for k conditions).

        Parameters
        ----------
        value : float
            Test statistic value.

        df : int
            degrees of freedom of the test

        conf_lev : float
            Confidence interval, eg, 0.9

        Returns
        -------
        (conf_lower, conf_upper) : Tuple of floats
            Upper and lower confidence bound of confidence interval.
        """
        # Too few samples for an interval
        if df <= 1:
            return (-1., 1.)

        # Confidence interval is two-sided
        c_int = (1. - (1. - conf_lev) / 2.)

        with np.errstate(divide='ignore'):
            value_z = np.arctanh(np.clip(value, -1., 1.))
        half_width = stats.norm.ppf(c_int) / np.sqrt(df - 1.)
        conf_lower = np.tanh(value_z - half_width)
        conf_upper = np.tanh(value_z + half_width)
        return (conf_lower, conf_upper)


    def get_model_selection_criterion(self, j, parents, tau_max=0, criterion='bic',
                                      cut_off='2xtau_max'):
        """Returns model selection criterion modulo constants.

        Fits a linear model of the parents to variable j and returns the
        information criterion T log(RSS/T) + penalty (lower is better). Used to
        optimise pc_alpha: BIC (default) when choosing pc_alpha of PCMCI+,
        J-PCMCI+ and the PC algorithm, AIC in the condition selection (PC1)
        of PCMCI.

        Parameters
        ----------
        j : int
            Index of target variable in data array.

        parents : list
            List of form [(0, -1), (3, -2), ...] containing parents.

        tau_max : int, optional (default: 0)
            Maximum time lag. This may be used to make sure that estimates for
            different lags in X, Z, all have the same sample size.

        criterion : {'bic', 'aic', 'corrected_aic'}, optional (default: 'bic')
            Information criterion: BIC, AIC or small-sample corrected AIC.

        cut_off : {'2xtau_max', 'max_lag', 'tau_max', 'max_lag_or_tau_max'}
            How many samples to cutoff at the beginning. See construct_array().

        Returns
        -------
        score : float
            Model score.
        """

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

        y = self._get_single_residuals(array, target_var=1, return_means=False)
        # Get RSS
        rss = (y**2).sum()
        # Number of parameters dim includes dummy x, therefore -1 which includes de-meaning 
        p = dim - 1

        # -2 log-likelihood of the Gaussian linear model is T log(RSS/T) up
        # to a constant per sample. Dividing by T matters if the sample size
        # differs between parent sets (missing values, masks).
        return _information_criterion(T * np.log(rss / T), p, T, criterion)
