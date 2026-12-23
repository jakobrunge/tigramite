# Tigramite causal discovery for time series: GLDF, non-homogeneous causal
# graph discovery (Rabel and Runge, 2025, https://arxiv.org/abs/2511.21537).
#
# Author: Martin Rabel
# Copyright (C) 2025-2026 Martin Rabel
#
# License: GNU General Public License v3.0
#
# Integrated into tigramite from the reference implementation
# https://github.com/martin-rabel/Causal_GLDF (GPL-3.0).

"""Tigramite's causal discovery methods as abstract CD-algorithms of GLDF.

The methods run on a generalized conditional independence test (the
pseudo-test of a state, see :py:meth:`Controller.run_cd
<tigramite.gldf.hccd.Controller.run_cd>`). Time series methods: PCMCI,
PCMCI+ and LPCMCI. Methods for IID (e.g. spatial) data: the PC algorithm
(``PCalg.run_non_timeseries_version_of('run_pcalg', ...)``) and FCI (``SVARFCI`` without lags).
"""

import numpy as np

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.pcmciplus import PCMCIplus
from tigramite.pcalg import PCalg
from tigramite.lpcmci import LPCMCI
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.warning_codes import nested_run

from ..hccd import (IHandleExplicitTransitionToMCI, CI_Identifier,
                    CI_Identifier_TimeSeries, abstract_cit_t, abstract_cd_t)
from ..data_management import IManageData


class WrapCIT_TigramiteIndexing:
    """Generalized CIT in the form of a tigramite conditional independence
    test. The test result is binary: p-value 0 and value 1 for dependence,
    p-value 1 and value 0 for independence, so that the decisions of the
    discovery methods do not depend on their significance levels.

    :param generalized_cit: generalized CIT (True for dependence)
    :type generalized_cit: abstract_cit_t
    :param iid: whether the data are IID; then the variables are indexed by
        integers instead of (variable, lag) tuples, defaults to False
    :type iid: bool, optional
    """
    measure = "gldf"
    significance = "gldf"
    confidence = None
    two_sided = False

    def __init__(self, generalized_cit: abstract_cit_t, iid: bool = False):
        self.generalized_cit = generalized_cit
        self.iid = iid

    def set_dataframe(self, dataframe) -> None:
        """The generalized test has its own data (no-op)."""

    def run_test(self, X: list, Y: list, Z: list = None, tau_max: int = 0,
                 **kwargs) -> tuple:
        """Run the generalized CIT for univariate X and Y.

        :param X: List with one (variable, lag) tuple.
        :param Y: List with one (variable, lag) tuple.
        :param Z: List of (variable, lag) tuples, defaults to None.
        :param tau_max: Unused, kept for compatibility with tigramite tests.
        :return: (value, p-value, dependent)
        :rtype: tuple[float, float, bool]
        """
        if len(X) != 1 or len(Y) != 1:
            raise NotImplementedError("Currently this implementation supports only univariate X, Y.")
        Z = [] if Z is None else list(Z)
        if self.iid:
            if any(lag != 0 for _, lag in list(X) + list(Y) + Z):
                raise ValueError("IID data have no lags.")
            ci = CI_Identifier(idx_x=X[0][0], idx_y=Y[0][0],
                               idx_list_z=[var for var, _ in Z])
        else:
            ci = CI_Identifier_TimeSeries(idx_x=X[0], idx_y=Y[0], idx_list_z=Z)
        result = bool(self.generalized_cit(ci))
        return (1.0 if result else 0.0), (0.0 if result else 1.0), result

    def get_measure(self, X, Y, Z=None, tau_max=0, **kwargs) -> float:
        """Value of the binary test (1 for dependence).

        :param X: List with one (variable, lag) tuple.
        :param Y: List with one (variable, lag) tuple.
        :param Z: List of (variable, lag) tuples, defaults to None.
        :param tau_max: Unused, kept for compatibility with tigramite tests.
        """
        return self.run_test(X, Y, Z, tau_max)[0]

    def get_confidence(self, *args, **kwargs):
        """No confidence intervals for binary tests."""
        return None


def _dummy_dataframe(data_format: IManageData) -> pp.DataFrame:
    """Dataframe of the right shape for the discovery classes. The values
    are never used: all tests go through the generalized CIT."""
    # time series on a grid: the time axis sets the size
    length = (data_format.time_length() if hasattr(data_format, "time_length")
              else data_format.total_sample_size())
    return pp.DataFrame(np.zeros((length, data_format.number_of_variables())))


class _NotifyTransitions:
    """Mixin that notifies the transition callback when PCMCI-type methods
    enter the PC1 phase and the MCI phase."""

    def _enter_pc1(self):
        if self.mci_transition_callback is not None:
            self.mci_transition_callback.enter_pc1()

    def _enter_mci(self):
        if self.mci_transition_callback is not None:
            self.mci_transition_callback.enter_mci()

    def run_pc1_phase(self, *args, **kwargs):
        self._enter_pc1()
        return super().run_pc1_phase(*args, **kwargs)

    def __call__(self, generalized_cit: abstract_cit_t):
        self.cond_ind_test = WrapCIT_TigramiteIndexing(generalized_cit)
        with nested_run():
            return self._run(**self.runtime_args)['graph']


class WrapPCMCI(_NotifyTransitions, PCMCI):
    """PCMCI on a generalized CIT, see :py:func:`alg_pcmci`."""

    def __init__(self, data_format: IManageData,
                 mci_transition_callback: IHandleExplicitTransitionToMCI = None,
                 pcmci_obj_init_args: dict = {}, pcmci_obj_run_args: dict = {}):
        PCMCI.__init__(self, dataframe=_dummy_dataframe(data_format),
                       cond_ind_test=WrapCIT_TigramiteIndexing(None),
                       **pcmci_obj_init_args)
        self.mci_transition_callback = mci_transition_callback
        self.runtime_args = dict(pcmci_obj_run_args)
        self._run = self.run_pcmci

    def run_mci(self, *args, **kwargs):
        self._enter_mci()
        return super().run_mci(*args, **kwargs)


class WrapPCMCIplus(_NotifyTransitions, PCMCIplus):
    """PCMCI+ on a generalized CIT, see :py:func:`alg_pcmciplus`."""

    def __init__(self, data_format: IManageData,
                 mci_transition_callback: IHandleExplicitTransitionToMCI = None,
                 pcmci_obj_init_args: dict = {}, pcmci_obj_run_args: dict = {}):
        PCMCIplus.__init__(self, dataframe=_dummy_dataframe(data_format),
                           cond_ind_test=WrapCIT_TigramiteIndexing(None),
                           **pcmci_obj_init_args)
        self.mci_transition_callback = mci_transition_callback
        # With binary p-values all conflicts tie; mark them as conflicts.
        self.runtime_args = dict(conflict_resolution=True)
        self.runtime_args.update(pcmci_obj_run_args)
        self._run = self.run_pcmciplus

    def _pcmciplus_mci_skeleton_phase(self, *args, **kwargs):
        self._enter_mci()
        return super()._pcmciplus_mci_skeleton_phase(*args, **kwargs)


class WrapLPCMCI(LPCMCI):
    """LPCMCI on a generalized CIT, see :py:func:`alg_lpcmci`."""

    def __init__(self, data_format: IManageData, lpcmci_obj_init_args: dict = {},
                 lpcmci_obj_run_args: dict = {}):
        LPCMCI.__init__(self, dataframe=_dummy_dataframe(data_format),
                        cond_ind_test=WrapCIT_TigramiteIndexing(None),
                        **lpcmci_obj_init_args)
        self.runtime_args = dict(lpcmci_obj_run_args)

    def __call__(self, generalized_cit: abstract_cit_t):
        self.cond_ind_test = WrapCIT_TigramiteIndexing(generalized_cit)
        with nested_run():
            return self.run_lpcmci(**self.runtime_args)['graph']


class WrapPCalg(PCalg):
    """PC algorithm for IID data on a generalized CIT, see :py:func:`alg_pc`."""

    def __init__(self, data_format: IManageData, pc_obj_init_args: dict = {},
                 pc_obj_run_args: dict = {}):
        PCalg.__init__(self, dataframe=_dummy_dataframe(data_format),
                       cond_ind_test=WrapCIT_TigramiteIndexing(None, iid=True),
                       **pc_obj_init_args)
        # With binary p-values all conflicts tie; mark them as conflicts.
        self.runtime_args = dict(conflict_resolution=True)
        self.runtime_args.update(pc_obj_run_args)

    def __call__(self, generalized_cit: abstract_cit_t):
        self.cond_ind_test = WrapCIT_TigramiteIndexing(generalized_cit, iid=True)
        with nested_run():
            results = self.run_non_timeseries_version_of('run_pcalg',
                                                         self.runtime_args)
        return results['graph'][:, :, 0]


class WrapFCI(SVARFCI):
    """FCI for IID data (SVAR-FCI without lags) on a generalized CIT, see
    :py:func:`alg_fci`."""

    def __init__(self, data_format: IManageData, fci_obj_init_args: dict = {},
                 fci_obj_run_args: dict = {}):
        SVARFCI.__init__(self, dataframe=_dummy_dataframe(data_format),
                         cond_ind_test=WrapCIT_TigramiteIndexing(None, iid=True),
                         **fci_obj_init_args)
        self.runtime_args = dict(tau_max=0)
        self.runtime_args.update(fci_obj_run_args)

    def __call__(self, generalized_cit: abstract_cit_t):
        self.cond_ind_test = WrapCIT_TigramiteIndexing(generalized_cit, iid=True)
        with nested_run():
            return self.run_svarfci(**self.runtime_args)['graph'][:, :, 0]


def alg_pcmci(data_format: IManageData, mci_transition_callback: IHandleExplicitTransitionToMCI=None, pcmci_obj_init_args: dict={}, pcmci_obj_run_args: dict={}) -> abstract_cd_t:
    """
    Get PCMCI [RNK+19]_ implementation from tigramite. Use with :py:class:`ControllerTimeseriesMCI<tigramite.gldf.hccd.ControllerTimeseriesMCI>`.

    :param data_format: data manager
    :type data_format: IManageData
    :param mci_transition_callback: transition callback (typically :py:class:`IndependenceAtoms_TimeSeries<tigramite.gldf.independence_atoms.IndependenceAtoms_TimeSeries>`), notified when PCMCI enters the PC1 and the MCI phase
    :type mci_transition_callback: IHandleExplicitTransitionToMCI
    :param pcmci_obj_init_args: forwarded to tigramite's PCMCI constructor
    :type pcmci_obj_init_args: dict
    :param pcmci_obj_run_args: forwarded to tigramite's PCMCI.run_pcmci
    :type pcmci_obj_run_args: dict
    :return: PCMCI as abstract CD-algorithm.
    :rtype: abstract_cd_t
    """
    return WrapPCMCI(data_format=data_format, mci_transition_callback=mci_transition_callback,
                     pcmci_obj_init_args=pcmci_obj_init_args, pcmci_obj_run_args=pcmci_obj_run_args)

def alg_pcmciplus(data_format: IManageData, mci_transition_callback: IHandleExplicitTransitionToMCI=None, pcmci_obj_init_args: dict={}, pcmci_obj_run_args: dict={}) -> abstract_cd_t:
    """
    Get PCMCI+ [R20]_ implementation from tigramite. Use with :py:class:`ControllerTimeseriesMCI<tigramite.gldf.hccd.ControllerTimeseriesMCI>`.

    :param data_format: data manager
    :type data_format: IManageData
    :param mci_transition_callback: transition callback (typically :py:class:`IndependenceAtoms_TimeSeries<tigramite.gldf.independence_atoms.IndependenceAtoms_TimeSeries>`), notified when PCMCI+ enters the PC1 phase and the contemporaneous (MCI) phase
    :type mci_transition_callback: IHandleExplicitTransitionToMCI
    :param pcmci_obj_init_args: forwarded to tigramite's PCMCIplus constructor
    :type pcmci_obj_init_args: dict
    :param pcmci_obj_run_args: forwarded to tigramite's PCMCIplus.run_pcmciplus (default conflict_resolution=True: with binary test results all conflicts tie)
    :type pcmci_obj_run_args: dict
    :return: PCMCI+ as abstract CD-algorithm.
    :rtype: abstract_cd_t
    """
    return WrapPCMCIplus(data_format=data_format, mci_transition_callback=mci_transition_callback,
                         pcmci_obj_init_args=pcmci_obj_init_args, pcmci_obj_run_args=pcmci_obj_run_args)

def alg_lpcmci(data_format: IManageData, lpcmci_obj_init_args: dict={}, lpcmci_obj_run_args: dict={}) -> abstract_cd_t:
    """
    Get LPCMCI [GR20]_ implementation from tigramite. Use with :py:class:`ControllerTimeseriesLPCMCI<tigramite.gldf.hccd.ControllerTimeseriesLPCMCI>`.

    *Note: In this case a transition callback* :py:class:`IHandleExplicitTransitionToMCI<tigramite.gldf.hccd.IHandleExplicitTransitionToMCI>` *is*
    *notified by the controller* :py:class:`ControllerTimeseriesLPCMCI<tigramite.gldf.hccd.ControllerTimeseriesLPCMCI>`\\ *.*

    :param data_format: data manager
    :type data_format: IManageData
    :param lpcmci_obj_init_args: forwarded to tigramite's LPCMCI constructor
    :type lpcmci_obj_init_args: dict
    :param lpcmci_obj_run_args: forwarded to tigramite's LPCMCI.run_lpcmci
    :type lpcmci_obj_run_args: dict
    :return: LPCMCI as abstract CD-algorithm.
    :rtype: abstract_cd_t
    """
    return WrapLPCMCI(data_format=data_format, lpcmci_obj_init_args=lpcmci_obj_init_args, lpcmci_obj_run_args=lpcmci_obj_run_args)

def alg_pc(data_format: IManageData, pc_obj_init_args: dict={}, pc_obj_run_args: dict={}) -> abstract_cd_t:
    """
    Get the PC algorithm [SG91]_ for IID data from tigramite (order-independent
    skeleton as in PC-stable). Use with :py:class:`Controller<tigramite.gldf.hccd.Controller>`.

    :param data_format: data manager for IID data
    :type data_format: IManageData
    :param pc_obj_init_args: forwarded to tigramite's PCalg constructor
    :type pc_obj_init_args: dict
    :param pc_obj_run_args: forwarded to tigramite's PCalg.run_non_timeseries_version_of('run_pcalg', ...) (default conflict_resolution=True)
    :type pc_obj_run_args: dict
    :return: PC algorithm as abstract CD-algorithm.
    :rtype: abstract_cd_t
    """
    return WrapPCalg(data_format=data_format, pc_obj_init_args=pc_obj_init_args, pc_obj_run_args=pc_obj_run_args)

def alg_fci(data_format: IManageData, fci_obj_init_args: dict={}, fci_obj_run_args: dict={}) -> abstract_cd_t:
    """
    Get FCI [SGS01]_ for IID data from tigramite (SVAR-FCI without lags). Use with :py:class:`Controller<tigramite.gldf.hccd.Controller>`.

    :param data_format: data manager for IID data
    :type data_format: IManageData
    :param fci_obj_init_args: forwarded to tigramite's SVARFCI constructor
    :type fci_obj_init_args: dict
    :param fci_obj_run_args: forwarded to tigramite's SVARFCI.run_svarfci (tau_max=0)
    :type fci_obj_run_args: dict
    :return: FCI as abstract CD-algorithm.
    :rtype: abstract_cd_t
    """
    return WrapFCI(data_format=data_format, fci_obj_init_args=fci_obj_init_args, fci_obj_run_args=fci_obj_run_args)
