"""Tigramite causal discovery for time series."""

# Authors: Tom Hochsprung, Jakob Runge
#
# License: GNU General Public License v3.0

import numpy as np
import warnings

from scipy.stats import chi2, f as f_dist, normaltest
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.dummy import DummyClassifier

from tigramite.independence_tests.independence_tests_base import (
    CondIndTest, _information_criterion)


def _convert_to_one_hot(data, nb_classes):
    """Convert an iterable of indices to one-hot encoded labels.

    Parameters
    ----------
    data : iterable
        Category labels.
    nb_classes : int
        Number of classes.
    """
    targets = np.array(data).reshape(-1).tolist()
    # categories need to be mapped to 0, 1, ... in this function
    s = sorted(set(targets))
    targets = [s.index(i) for i in targets]
    targets = np.array(targets)
    return np.eye(nb_classes)[targets]


def _one_hot_encode(X, var_type):
    """A function that one-hot encodes all categorical components of X

    Parameters
    ----------
    X : array of shape (T, dim)
        Data whose categorical components are encoded.
    var_type : array-like of shape (dim,)
        1 for categorical and 0 for continuous components of X.
    """

    T, dim = X.shape
    X_new = np.empty([T, 0])
    # componentwise dummy-encoding (if necessary, otherwise, keep component as usual):
    for i in range(0, len(var_type)):
        if var_type[i] == 1:
            nb_classes = len(set(X[:, i]))
            X_new = np.hstack((X_new, _convert_to_one_hot(X[:, i].astype(int), nb_classes=nb_classes)))
        elif var_type[i] == 0:
            X_new = np.hstack((X_new, X[:, i].reshape((T, 1))))
        else:
            raise ValueError("data_type only allows entries in {0, 1}")
    return X_new


def _linear_predictions(X, y):
    """Predictions of the least-squares regression of y on X with intercept.

    The one-hot columns of a categorical variable and the intercept are
    linearly dependent, so the design matrix is rank deficient. lstsq with
    rcond=None sets the zero singular values aside. The linear regression
    of older scikit-learn versions did not do this reliably and could
    return a wrong fit.
    """
    design = np.hstack((np.ones((X.shape[0], 1)), X))
    return design @ np.linalg.lstsq(design, y, rcond=None)[0]


def _design_rank(X):
    """Rank of the design matrix (X with an intercept column)."""
    return int(np.linalg.matrix_rank(np.hstack((np.ones((X.shape[0], 1)), X))))


class RegressionCI(CondIndTest):
    r"""Flexible parametric conditional independence tests for continuous, categorical, or mixed data.

    Asymptotically equivalent to the tests for mixed data suggested in

    Tsagris, Michail, et al. "Constraint-based causal discovery with mixed
    data." International journal of data science and analytics 6
    (2018): 19-30.

    For a continuous dependent variable the regressions are compared with
    the F-test, as in the above reference, which is exact for Gaussian
    errors also for few samples. For a categorical dependent variable the
    likelihood ratio test with the Chi^2 null distribution is used, which is
    valid asymptotically. 

    Assumes one-dimensional X, Y. But can be combined with PairwiseMultCI to
    obtain a test for multivariate X, Y.

    Notes
    -----
    To test :math:`X \perp Y | Z`, the regressions Y|XZ vs Y|Z, or, depending
    on certain criteria, X|YZ vs X|Z are compared. For that, the notion of
    the deviance is employed. If the fits of the respective regressions do
    not differ significantly (measured using the deviance), the null
    hypothesis of conditional independence is "accepted". This approach
    assumes that X and Y are univariate, and Z can be either empty,
    univariate or multivariate. Moreover, this approach works for all
    combinations of "discrete" and "continuous" X, Y and respective columns
    of Z; depending on the case, linear regression or multinomial regression
    is employed.

    Assumes one-dimensional X, Y.

    Parameters
    ----------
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
                 **kwargs):
        
        # Set up the member variables
        self._measure = 'regression_ci'
        self.two_sided = False
        self.residual_based = False
        self.recycle_residuals = False

        CondIndTest.__init__(self, **kwargs)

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
        
        if dataframe.data_type is None:
            raise ValueError("data_type cannot be None for RegressionCI.")
        dataframe._check_mask(dataframe.data_type)

    def get_dependence_measure(self, array, xyz, data_type):
        """Returns test statistic.

        Parameters
        ----------
        array : array-like
            data array with X, Y, Z in rows and observations in columns.

        xyz : array of ints
            XYZ identifier array of shape (dim,).

        data_type : array-like
            array of same shape as array which describes whether samples
            are continuous or discrete: 0s for continuous and
            1s for discrete

        Returns
        -------
        val : float
            test estimate.
        """

        def calc_deviance_logistic(X, y, var_type):
            """Calculates the deviance (i.e., -2 * log-likelihood) for a multinomial logistic regression
            (with standard regression assumptions)

            Parameters
            ----------
            X : array of shape (T, dim)
                Predictors.
            y : array of shape (T,) or (T, 1)
                Categorical target.
            var_type : array-like of shape (dim,)
                1 for categorical and 0 for continuous components of X.

            """

            # 1-hot-encode all categorical columns
            X = _one_hot_encode(X, var_type=var_type)
            y = np.ravel(y).astype('int')
            # do logistic regression, if y only contains one class, return zero.
            if len(np.unique(y)) < 2:
                model = DummyClassifier(strategy="constant", constant=y[0])
                model.fit(X, y)
                deviance = 0.
                warnings.warn("Constant array detected, CI test ill-defined!")
            else:
                model = LogisticRegression(solver='newton-cholesky')   # was 'lbfgs' before
                model.fit(X, y)
                deviance = 2 * metrics.log_loss(y, model.predict_proba(X), normalize=False)
            
            # Number of free parameters: for each of the n_classes - 1 free
            # classes an intercept and one coefficient per linearly
            # independent column of X (the one-hot columns of a categorical
            # variable and the intercept are linearly dependent)
            dof = (len(np.unique(y)) - 1) * _design_rank(X)

            return deviance, dof

        def calc_deviance_linear(X, y, var_type):
            """Calculates the deviance (i.e., -2 * log-likelihood) for a linear regression
            (with standard regression assumptions)

            Parameters
            ----------
            X : array of shape (T, dim)
                Predictors.
            y : array of shape (T,) or (T, 1)
                Continuous target.
            var_type : array-like of shape (dim,)
                1 for categorical and 0 for continuous components of X.

            """

            n, p = X.shape  # p is not important for later
            # 1-hot-encode all categorical columns
            X = _one_hot_encode(X, var_type = var_type)
            y = np.ravel(y)
            if y.std() == 0.: 
                warnings.warn("Constant array detected, CI test ill-defined!")
            # predictions of the linear regression
            preds = _linear_predictions(X, y)
            # residual sum of squares
            rss = np.sum(np.power((preds - y), 2))
            # deviance (only the term with the rss-term is important, the rest cancels out later anyway)
            # deviance is calculated as -2*log-likelihood
            deviance = n * np.log(2 * np.pi) + n * np.log(rss / n) + n
            # Number of free parameters: the intercept and one coefficient
            # per linearly independent column of X (the one-hot columns of a
            # categorical variable and the intercept are linearly dependent)
            dof = _design_rank(X)
            return deviance, dof

        def entropy(series):
            value, counts = np.unique(series, return_counts=True)
            norm_counts = counts / counts.sum()
            return -(norm_counts * np.log(norm_counts)).sum()

        x_indices = np.where(xyz == 0)[0]
        y_indices = np.where(xyz == 1)[0]
        z_indices = np.where(xyz == 2)[0]

        x = array[x_indices].T
        y = array[y_indices].T

        x_type = data_type[x_indices]
        y_type = data_type[y_indices]

        if len(z_indices) == 0:
            z = np.ones((array.shape[1], 1))
            z_type = [0]
        else:
            z = array[z_indices].T
            z_type = data_type[z_indices]
            z_type = z_type.max(axis=1)

        # check whether within X and within Y all datapoints have the same datatype
        if ((x_type.max() != x_type.min()) or (y_type.max() != y_type.min())):
            raise ValueError("All samples regarding X or respectively Y must have the same datatype")
        
        x_type = x_type.max()
        y_type = y_type.max()

        # if z was (originally) None, then just an intercept is fitted ...
        # Now, different cases for X discrete/continuous and Y discrete/continuous
        
        # Case 1: X continuous, Y continuous
        if (x_type == 0) and (y_type == 0):
            # Use the more normal variable as dependent variable. With the
            # F-test the p-value does not depend on this choice (it equals
            # that of ParCorr).
            if normaltest(x)[0] >= normaltest(y)[0]:
                dep_var = y
                rest = np.hstack((x, z))
                rest_type = np.hstack((x_type, z_type))
            else:
                dep_var = x
                rest = np.hstack((y, z))  
                rest_type = np.hstack((y_type, z_type))
              
            # Fit dep_var | Z
            dev1, dof1 = calc_deviance_linear(z, dep_var, var_type = z_type)
            # Fit dep_var | Z and the other variable
            dev2, dof2 = calc_deviance_linear(rest, dep_var, var_type=rest_type)
            # print(dev1, dev2, np.abs(dev1 - dev2))

        # Case 2: X discrete, Y continuous
        elif (x_type == 1) and (y_type == 0):
            xz = np.hstack((x, z))
            # Fit Y | Z
            dev1, dof1 = calc_deviance_linear(z, y, var_type = z_type)
            # Fit Y | XZ
            dev2, dof2 = calc_deviance_linear(xz, y, var_type = np.hstack((x_type, z_type)))
        
        # Case 3: X continuous, Y discrete
        elif (x_type == 0) and (y_type == 1):
            yz = np.hstack((y, z))
            # Fit X | Z
            dev1, dof1 = calc_deviance_linear(z, x, var_type = z_type)
            # Fit X | YZ
            dev2, dof2 = calc_deviance_linear(yz, x, var_type = np.hstack((y_type, z_type)))
        
        # Case 4: X discrete, Y discrete
        elif (x_type == 1) and (y_type == 1):
            # Use the variable with smaller entropy as dependent variable.
            # Either choice gives a valid likelihood ratio test; this is a
            # heuristic.
            if entropy(x) >= entropy(y):
                dep_var = y
                rest = np.hstack((x, z))
                rest_type = np.hstack((x_type, z_type))
            else:
                dep_var = x
                rest = np.hstack((y, z))  
                rest_type = np.hstack((y_type, z_type))
            # xz = np.hstack((x, z))
            # Fit dep_var | Z
            dev1, dof1 = calc_deviance_logistic(z, dep_var, var_type = z_type)
            # Fit dep_var | Z and the other variable
            dev2, dof2 = calc_deviance_logistic(rest, dep_var, var_type=rest_type)
        linear = not ((x_type == 1) and (y_type == 1))

        # calculate the difference between the deviance for the smaller and for the larger model
        # (i.e., the actual deviance)
        stat = dev1 - dev2
        # Degrees of freedom of the likelihood ratio test: number of added
        # free parameters (at least one, e.g. for a constant variable, for
        # which stat = 0 and the p-value is 1)
        dof = max(dof2 - dof1, 1)

        if linear:
            # F-test of the nested linear regressions: with T samples and
            # dof2 parameters of the larger model, the residual sums of
            # squares satisfy RSS1 / RSS2 = exp(stat / T) and
            # F = (RSS1 - RSS2) / dof / (RSS2 / (T - dof2)).
            T = array.shape[1]
            self._temp_test = ('F', dof, T - dof2, T)
        else:
            self._temp_test = ('chi2', dof)
        return stat

    def get_analytic_significance(self, value, T, dim, xyz):
        """Return the p_value of test statistic.

        For a continuous dependent variable from the F-test of the nested
        linear regressions (exact for Gaussian errors); with no residual degree
        of freedom left (e.g. many categories in Z) the p-value is nan. For a
        categorical dependent variable from the chi-square distribution of
        the likelihood ratio statistic with 'dof' degrees of freedom.

        Parameters
        ----------
        value : float
            Test statistic value.
        T : int
            Sample length (not used; the degrees of freedom are those computed
            with the test statistic).
        dim : int
            Dimensionality, i.e., number of features (not used).
        xyz : array of ints
            XYZ identifier array of shape (dim,) (not used).

        """
                      
        test = self._temp_test
        del self._temp_test
        if test[0] == 'chi2':
            return chi2.sf(value, test[1])
        _, dof, df_resid, T_here = test
        if df_resid < 1:
            return np.nan
        with np.errstate(over='ignore'):
            f_value = np.expm1(max(value, 0.) / T_here) * df_resid / dof
        return f_dist.sf(f_value, dof, df_resid)

    def get_model_selection_criterion(self, j, parents, tau_max=0, criterion='bic',
                                      cut_off='2xtau_max'):
        """Returns an information criterion of the regression model of j.

        Uses the same models as the test: for a continuous j a Gaussian linear
        regression, for a discrete j a multinomial logistic regression, on
        the parents with discrete parents one-hot encoded. Returns -2
        log-likelihood plus the penalty of the criterion. The parameters are
        the effective number of regression coefficients plus the intercept
        (times the number of categories minus one for a discrete j). Used to
        optimise pc_alpha.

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
            Model score (lower is better).
        """
        array, xyz, type_array = self._get_model_selection_array(
            j, parents, tau_max, cut_off)
        T = array.shape[1]
        iy = np.where(xyz == 1)[0][0]
        y = array[iy]
        y_type = int(np.max(type_array[iy]))
        z_indices = np.where(xyz == 2)[0]
        if len(z_indices) > 0:
            z = _one_hot_encode(array[z_indices].T,
                                var_type=type_array[z_indices].max(axis=1))
            # Effective number of coefficients (one-hot columns of a variable
            # are collinear with the intercept)
            n_coeffs = np.linalg.matrix_rank(np.hstack((np.ones((T, 1)), z))) - 1
        else:
            z = np.empty((T, 0))
            n_coeffs = 0

        if y_type == 0:
            if z.shape[1] > 0:
                preds = _linear_predictions(z, y)
            else:
                preds = np.full(T, y.mean())
            rss = max(np.sum((y - preds)**2), np.finfo(float).tiny)
            minus_two_loglik = T * np.log(rss / T)
            n_params = n_coeffs + 1
        else:
            y = y.astype(int)
            classes, counts = np.unique(y, return_counts=True)
            n_classes = len(classes)
            if n_classes < 2:
                return 0.
            if z.shape[1] > 0:
                model = LogisticRegression(solver='newton-cholesky')
                model.fit(z, y)
                minus_two_loglik = 2. * metrics.log_loss(
                    y, model.predict_proba(z), labels=model.classes_,
                    normalize=False)
            else:
                minus_two_loglik = -2. * np.sum(counts * np.log(counts / T))
            n_params = (n_classes - 1) * (n_coeffs + 1)
        return _information_criterion(minus_two_loglik, n_params, T, criterion)
