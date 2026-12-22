"""Tigramite causal discovery for time series."""

# Authors: Wiebke Günther, Jakob Runge
#
# License: GNU General Public License v3.0

from __future__ import print_function
import numpy as np
import warnings

from .parcorr import ParCorr
from .robust_parcorr import RobustParCorr
from .independence_tests_base import (
    _information_criterion)
# from tigramite.independence_tests.parcorr import ParCorr
# from tigramite.independence_tests.robust_parcorr import RobustParCorr
from tigramite import data_processing as pp
from tigramite._too_few_samples import (ill_conditioned_regression,
                                         note_rounding)


class ParCorrWLS(ParCorr):
    r"""Weighted partial correlation test.

    Partial correlation is estimated through linear weighted least squares (WLS)
    regression and a test for non-zero linear Pearson correlation on the
    residuals.
    Either the variances, i.e. weights, are known, or they can be estimated using non-parametric regression
    (using k nearest neighbour).

    Notes
    -----
    To test :math:`X \perp Y | Z`, first :math:`Z` is regressed out from
    :math:`X` and :math:`Y` assuming the  model

    .. math::  X & =  Z \beta_X + \epsilon_{X} \\
        Y & =  Z \beta_Y + \epsilon_{Y}

    using WLS regression with an intercept. Here, we do not assume
    homoskedasticity of the error terms.
    Then the dependency of the residuals is tested with
    the Pearson correlation test.

    .. math::  \rho\left(r_X, r_Y\right)

    For the ``significance='analytic'`` Student's-*t* distribution with
    :math:`T-D_Z-2` degrees of freedom is implemented.

    Parameters
    ----------
    gt_std_matrix: array-like, optional (default: None)
        Standard deviations of the noise of shape (T, nb_nodes)
    expert_knowledge: string or dict (default: time-dependent heteroskedasticity)
        Either string "time-dependent heteroskedasticity" meaning that every variable only has time-dependent
        heteroskedasticity, or string "homoskedasticity" where we assume homoskedasticity for all variables, or
        dictionary containing expert knowledge about heteroskedastic relationships as list of tuples or strings.
    window_size: int (default: 10)
        Number of samples whose absolute regression residuals are averaged to
        estimate the standard deviation of the noise at a sample: the samples
        closest in time (time-dependent heteroskedasticity) or closest in the
        value of the heteroskedasticity-inducing parent, in a window centred
        at the sample.
    robustify: bool (default: False)
        Indicates whether the robust partial correlation test should be used, i.e. whether the data should be
        transformed to normal marginals before testing. The weights are then
        estimated on the transformed data. Cannot be combined with
        gt_std_matrix.
    **kwargs :
        Arguments passed on to Parent class ParCorr.
    """

    # documentation

    def __init__(self, gt_std_matrix=None,
                 expert_knowledge="time-dependent heteroskedasticity",
                 window_size=10, robustify=False, **kwargs):

        if robustify and gt_std_matrix is not None:
            raise ValueError("robustify=True cannot be combined with "
                             "gt_std_matrix: the given standard deviations "
                             "refer to the original scale, but robustify "
                             "transforms the data to normal marginals before "
                             "weighting.")
        self.gt_std_matrix = gt_std_matrix
        self.expert_knowledge = expert_knowledge
        self.window_size = window_size
        self.robustify = robustify

        self.stds = None

        ParCorr.__init__(self,
                         recycle_residuals=False,  # Doesn't work with ParCorrWLS
                         **kwargs)
        self._measure = 'par_corr_wls'

    def _stds_preparation(self, X, Y, Z, tau_max=0, cut_off='2xtau_max', verbosity=0):
        """Helper function to bring expert_knowledge into standard form."""

        if self.expert_knowledge == "time-dependent heteroskedasticity":
            self.expert_knowledge = {variable: ["time-dependent heteroskedasticity"]
                                     for variable in range(self.dataframe.N)}
        elif self.expert_knowledge == "homoskedasticity":
            self.expert_knowledge = {}

    def _get_array(self, X, Y, Z, tau_max=0, cut_off='2xtau_max', verbosity=0, return_cleaned_xyz=True,
                   remove_constant_data=False):
        """Convenience wrapper around construct_array. Simultaneously, construct self.stds which needs to correspond
        to the variables in the array."""

        if self.measure in ['par_corr_wls']:
            if len(X) > 1 or len(Y) > 1:
                raise ValueError("X and Y for %s must be univariate." % self.measure)

        Z_orig = Z.copy()
        expert_knowledge_XY = []
        for var in [X[0][0], Y[0][0]]:
            if type(self.expert_knowledge) != str and var in self.expert_knowledge:
                expert_knowledge_XY += self.expert_knowledge[var]

        # add heteroskedasticity-inducing parents to Z (later these are removed again)
        # to obtain data cleaned the same as X and Y for weight estimation.
        # Work on a copy so that the caller's list Z is not modified, and add
        # each parent only once.
        Z = list(Z)
        for item in expert_knowledge_XY:
            if type(item) == tuple and item not in X + Y + Z:
                Z.append(item)

        # Call the _get_array function of the parent class
        if remove_constant_data:
            array, xyz, XYZ, data_type, nonzero_array, nonzero_xyz, nonzero_XYZ, nonzero_data_type = super()._get_array(
                X=X, Y=Y, Z=Z,
                tau_max=tau_max,
                cut_off=cut_off,
                verbosity=verbosity,
                remove_constant_data=remove_constant_data)

            X, Y, Z = XYZ
            self._sample_times = self._column_times(array.shape[1])
            flat_XYZ = X + Y + Z
            counter = None if (len(Z) - len(Z_orig)) <= 0 else -1 * (len(Z) - len(Z_orig))
            data_hs_parent = {}
            for i, item in enumerate(expert_knowledge_XY):
                if type(item) == tuple:
                    data_hs_parent[item] = array[flat_XYZ.index(item), :]

            # stds have to correspond to array without the zero-rows
            nonzero_array_copy = nonzero_array.copy()
            nonzero_X, nonzero_Y, nonzero_Z = nonzero_XYZ
            # If X or Y is constant, run_test returns val=0, pval=1 without
            # the weights
            if len(nonzero_X) > 0 and len(nonzero_Y) > 0:
                self._get_std_estimation(nonzero_array_copy, nonzero_X, nonzero_Y, nonzero_Z, tau_max,
                                         cut_off, verbosity, data_hs_parent)

            if data_type is not None:
                data_type = data_type[:counter]
                nonzero_data_type = nonzero_data_type[:counter]

            return array[:counter], xyz[:counter], (X, Y, Z[:counter]), data_type, \
                nonzero_array[:counter], nonzero_xyz[:counter], (nonzero_X, nonzero_Y, nonzero_Z[:counter]), \
                nonzero_data_type

        else:
            array, xyz, XYZ, data_type = super()._get_array(
                X=X, Y=Y, Z=Z,
                tau_max=tau_max,
                cut_off=cut_off,
                verbosity=verbosity,
                remove_constant_data=remove_constant_data)

            X, Y, Z = XYZ
            self._sample_times = self._column_times(array.shape[1])
            flat_XYZ = X + Y + Z
            counter = None if (len(Z) - len(Z_orig)) <= 0 else -1 * (len(Z) - len(Z_orig))

            # save the data of the heteroskedasticity inducing parents to use
            # for weight estimation, keyed by (var, lag) as in the branch above
            # and as looked up in _get_std_estimation
            data_hs_parent = {}
            for item in expert_knowledge_XY:
                if type(item) == tuple:
                    data_hs_parent[item] = array[flat_XYZ.index(item), :]

            array_copy = array.copy()
            self._get_std_estimation(array_copy, X, Y, Z, tau_max, cut_off, verbosity, data_hs_parent)
            if data_type is not None:
                data_type = data_type[:counter]

            return array[:counter], xyz[:counter], (X, Y, Z[:counter]), data_type

    def _estimate_std_time(self, arr, target_var):
        """
        Estimate the standard deviations of the error terms using the absolute-residuals approach. First calculate
        the absolute value of the residuals using OLS, then smooth them using a sliding window while keeping the time
        order of the residuals.
        In this way we can approximate variances that are time-dependent.

        Parameters
        ----------
        arr: array
            Data array of shape (dim, T)
        target_var: {0, 1}
            Variable to regress out conditions from.

        Returns
        -------
        std_est: array
            Standard deviation array of shape (T,)

        """
        resid = self._abs_residuals(arr, target_var)

        # average the absolute residuals in a window centred at each sample,
        # within each dataset and in time order (the columns of the array
        # concatenate the datasets, and with bootstrap they are resampled)
        times = getattr(self, '_sample_times', None)
        if times is None:
            return self._centred_moving_average(resid)
        _, groups, steps = times
        std_est = np.empty(len(resid))
        for group in np.unique(groups):
            columns = np.where(groups == group)[0]
            order = columns[np.argsort(steps[columns], kind='stable')]
            std_est[order] = self._centred_moving_average(resid[order])
        return std_est

    def _column_times(self, n_columns):
        """(dataset keys, dataset index, time step) of the columns of the
        last array of construct_array, or None if not available (e.g. for
        run_test_raw)."""
        dataframe = getattr(self, 'dataframe', None)
        used = getattr(dataframe, 'use_indices_dataset_dict', None)
        if not used:
            return None
        keys = list(used)
        groups = np.concatenate([np.full(len(used[key]), k, dtype=int)
                                 for k, key in enumerate(keys)])
        steps = np.concatenate([np.asarray(used[key], dtype=int)
                                for key in keys])
        if len(steps) != n_columns:
            return None
        return keys, groups, steps

    @staticmethod
    def _abs_residuals(arr, target_var):
        """Absolute residuals of an OLS regression with intercept of the
        variable target_var on the conditions in arr[2:]."""
        dim, T = arr.shape
        y = arr[target_var, :] - arr[target_var, :].mean()
        if dim > 2:
            z = arr[2:, :].T - arr[2:, :].mean(axis=1)
            beta_hat = np.linalg.lstsq(z, y, rcond=None)[0]
            y = y - np.dot(z, beta_hat)
        return np.abs(y)

    def _centred_moving_average(self, values):
        """Mean of values over a window of window_size samples centred at
        each sample; at the edges the window is shifted inwards."""
        n = len(values)
        csum = np.concatenate(([0.], np.cumsum(values)))
        lo = np.clip(np.arange(n) - self.window_size // 2, 0, n)
        hi = np.clip(lo + self.window_size, 0, n)
        lo = np.clip(hi - self.window_size, 0, n)
        return (csum[hi] - csum[lo]) / (hi - lo)

    def _estimate_std_parent(self, arr, target_var, target_lag, H, data_hs_parent):
        """
        Estimate the standard deviations of the error terms using a residual-based approach.
        First calculate the absolute value of the residuals using OLS, then smooth them by averaging over the k ones
        that are closest in H-value. In this way we are able to deal with parent-dependent heteroskedasticity.

        Parameters
        ----------
        arr: array
            Data array of shape (dim, T)
        target_var: {0, 1}
            Variable to obtain noise variance approximation for.
        target_lag: -int
            Lag of the variable to obtain noise variance approximation for.
        H: of the form [(var, -tau)], where var specifies the variable index and tau the time lag
            Variable to use for the sorting of the residuals, i.e. variable that the heteroskedasticity depends on.
        data_hs_parent: array
            Data row of the parent H.

        Returns
        -------
        std_est: array
            Standard deviation array of shape (T,)

        """
        T = arr.shape[1]
        resid = self._abs_residuals(arr, target_var)
        times = getattr(self, '_sample_times', None)
        if times is not None:
            # The parent of the variable at time t + target_lag is H at time
            # t + target_lag + H[1]; read it from the data of the dataset of
            # each sample (also for samples after gaps or from other
            # datasets). Samples without a parent value (before the start,
            # missing) get the mean of the estimated standard deviations.
            keys, groups, steps = times
            h = np.full(T, np.nan)
            missing_flag = getattr(self.dataframe, 'missing_flag', None)
            for k, key in enumerate(keys):
                columns = np.where(groups == k)[0]
                data = self.dataframe.values[key]
                when = steps[columns] + target_lag + H[1]
                ok = (when >= 0) & (when < len(data))
                values = np.full(len(columns), np.nan)
                values[ok] = data[when[ok], H[0]]
                if missing_flag is not None:
                    values[values == missing_flag] = np.nan
                h[columns] = values
            valid = np.where(~np.isnan(h))[0]
            std_est = np.empty(T)
            if len(valid) == 0:
                std_est[:] = np.mean(resid)
                return std_est
            # average the absolute residuals of the window_size samples
            # whose parent values are closest
            order = valid[np.argsort(h[valid], kind='stable')]
            std_est[order] = self._centred_moving_average(resid[order])
            std_est[np.isnan(h)] = std_est[valid].mean()
            return std_est
        # data_hs_parent holds the parent H = (var, H[1]) relative to the
        # reference time t of the array, i.e. the parent of the variable
        # at lag 0. The variable here is at time t + target_lag, so its
        # parent is the value of that row |target_lag| columns earlier.
        # The first |target_lag| samples have no parent value and get the
        # mean of the estimated standard deviations.
        lag = abs(target_lag)
        h = data_hs_parent[:T - lag]

        # average the absolute residuals of the window_size samples whose
        # parent values are closest (window centred in the parent order)
        order = np.argsort(h, kind='stable')
        std_est = np.empty(T - lag)
        std_est[order] = self._centred_moving_average(resid[lag:][order])
        return np.concatenate((np.full(lag, std_est.mean()), std_est))

    def _get_std_estimation(self, array, X, Y, Z=[], tau_max=0, cut_off='2xtau_max', verbosity=0, data_hs_parent=None):
        """Use expert knowledge on the heteroskedastic relationships contained in self.expert_knowledge to estimate the
        standard deviations of the error terms.
        The expert knowledge can specify whether there is sampling index / time dependent heteroskedasticity,
        heteroskedasticity with respect to a specified parent, or homoskedasticity.
        
        Parameters
        ----------
        array : array
            Data array of shape (dim, T)
            
        X, Y : list of tuples
            X,Y are of the form [(var, -tau)], where var specifies the
            variable index and tau the time lag.

        Z : list of tuples, optional (default: [])
            Conditions of the form [(var, -tau)].

        tau_max : int, optional (default: 0)
            Maximum time lag, passed to construct_array.

        cut_off : {'2xtau_max', 'max_lag', 'max_lag_or_tau_max'}
            How many samples to cutoff at the beginning. See construct_array().

        verbosity : int, optional (default: 0)
            Level of verbosity.

        data_hs_parent : dict, optional (default: None)
            Maps each heteroskedasticity-inducing parent (var, -tau) named in
            the expert knowledge to its data row in ``array``.

        Returns
        -------
        stds: array-like
            Array of standard deviations of error terms for X and Y of shape (2, T).
        """
        self._stds_preparation(X, Y, Z, tau_max, cut_off, verbosity)

        dim, T = array.shape
        if self.gt_std_matrix is not None:
            stds_dataframe = pp.DataFrame(self.gt_std_matrix,
                                          mask=self.dataframe.mask,
                                          missing_flag=self.dataframe.missing_flag,
                                          datatime={0: np.arange(len(self.gt_std_matrix[:, 0]))})
            stds, _, _, _ = stds_dataframe.construct_array(X=X, Y=Y, Z=Z,
                                                           tau_max=tau_max,
                                                           mask_type=self.mask_type,
                                                           return_cleaned_xyz=True,
                                                           do_checks=True,
                                                           remove_overlaps=True,
                                                           cut_off=cut_off,
                                                           verbosity=verbosity)
        else:
            # With robustify the test uses the data transformed to normal
            # marginals, so the weights are estimated on the same scale.
            # (The parent rows are only used through their ranks, which the
            # transformation preserves.)
            if self.robustify:
                array = RobustParCorr.trafo2normal(self, array)
            stds = np.ones((2, T))
            for count, variable in enumerate([X[0], Y[0]]):
                # Here we assume that it is known what the heteroskedasticity function depends on for every variable
                if variable[0] in self.expert_knowledge:
                    hs_source = self.expert_knowledge[variable[0]][0]
                    if hs_source == "time-dependent heteroskedasticity":
                        stds[count] = self._estimate_std_time(array, count)
                    elif type(hs_source) is tuple:
                        stds[count] = self._estimate_std_parent(array, count, variable[1],
                                                                hs_source, data_hs_parent[hs_source])

        self.stds = stds
        return stds

    def _get_single_residuals(self, array, target_var,
                              standardize=False,
                              return_means=False):
        """Returns residuals of weighted linear multiple regression.

        Performs a WLS regression of the variable indexed by target_var on the
        conditions Z. Here array is assumed to contain X and Y as the first two
        rows with the remaining rows (if present) containing the conditions Z.
        Optionally returns the estimated regression line.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns.

        target_var : {0, 1}
            Variable to regress out conditions from.

        standardize : bool, optional (default: False)
            Whether to standardize the array beforehand. Not needed for the
            partial correlation, since the regression includes an intercept
            and the correlation is scale-invariant.

        return_means : bool, optional (default: False)
            Whether to return the estimated regression line.

        Returns
        -------
        resid [, mean] : array-like
            The residual of the regression and optionally the estimated line.
        """
        dim, T = array.shape
        dim_z = dim - 2

        x_vals_sum = np.sum(array)
        x_vals_has_nan = np.isnan(x_vals_sum)
        if x_vals_has_nan:
            raise ValueError("array has nans")

        try:
            stds = self.stds[target_var]

        except TypeError:
            warnings.warn("No estimated or ground truth standard deviations supplied for weights. "
                          "Assume homoskedasticity, i.e. all weights are 1.")
            stds = np.ones(T)

        # Standardize
        if standardize:
            array -= array.mean(axis=1).reshape(dim, 1)
            std = array.std(axis=1)
            for i in range(dim):
                if std[i] != 0.:
                    array[i] /= std[i]
            if np.any(std == 0.) and self.verbosity > 0:
                warnings.warn("Possibly constant array!")
            x_vals_sum = np.sum(array)
            x_vals_has_nan = np.isnan(x_vals_sum)
            if x_vals_has_nan:
                raise ValueError("array has nans")
        y = np.copy(array[target_var, :])
        weights = np.reciprocal(stds)

        # Weighted least squares regression of y on the conditions with an
        # intercept (without conditions: on the intercept only). Without the
        # intercept, a nonzero mean of y would remain in the weighted
        # residuals as weights * mean and correlate the residuals of X and Y.
        z = np.ones((T, 1))
        if dim_z > 0:
            z = np.hstack((z, array[2:, :].T))
        beta_hat, _, _, sing = np.linalg.lstsq(z * weights[:, None],
                                               y * weights, rcond=None)
        mean = np.dot(z, beta_hat)
        resid = (y - mean) * weights
        if ill_conditioned_regression(sing, y * weights, beta_hat, resid,
                                      z.shape):
            note_rounding()
        if np.isnan(np.sum(resid)):
            raise ValueError("resid has nans")

        if return_means:
            return resid, mean
        return resid

    def get_dependence_measure(self, array, xyz, data_type=None):
        if self.robustify:
            array = RobustParCorr.trafo2normal(self, array)
        return ParCorr.get_dependence_measure(self, array, xyz)

    def get_shuffle_significance(self, array, xyz, value,
                                 return_null_dist=False,
                                 data_type=None):
        if self.robustify:
            array = RobustParCorr.trafo2normal(self, array)
        return ParCorr.get_shuffle_significance(self, array, xyz, value,
                                                return_null_dist=return_null_dist)

    def get_model_selection_criterion(self, j, parents, tau_max=0, criterion='bic',
                                      cut_off='2xtau_max'):
        """Returns an information criterion (BIC by default) modulo constants.

        Fits a linear model of the parents to variable j and returns the
        score. Leave-one-out cross-validation is asymptotically equivalent to
        AIC for ordinary linear regression models. Here used to determine
        optimal hyperparameters in PCMCI, in particular the pc_alpha value.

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
        X = [(j, 0)]  # dummy variable here
        Z = parents
        array, xyz, _, _ = self._get_array(X, Y, Z, tau_max=tau_max, cut_off=cut_off,
                                           verbosity=self.verbosity,
                                           return_cleaned_xyz=False)
        dim, T = array.shape

        # Transform to normal marginals
        if self.robustify:
            array = RobustParCorr.trafo2normal(self, array)

        y = self._get_single_residuals(array, target_var=1, return_means=False)
        # Get RSS
        rss = (y ** 2).sum()
        # Number of parameters
        p = dim - 1
        score = _information_criterion(T * np.log(rss / T), p, T, criterion)
        return score

