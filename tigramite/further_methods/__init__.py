"""Further causal discovery methods for time series.

Ported methods, mainly for comparison with the methods of tigramite. They
are PCMCIbase subclasses and work with the tigramite dataframe, link
assumptions, bootstrap aggregation and sliding windows.

  svarfci.py  : SVARFCI  -- SVAR-FCI (Malinsky and Spirtes, 2018), time series
                            with latent confounders.
  svarrfci.py : SVARRFCI -- SVAR-RFCI, the time series version of RFCI
                            (Colombo et al., 2012).
  tsboss.py   : TSBOSS   -- TS-BOSS (Castillo Mansilla and Ninad, 2026),
                            score-based Best Order Score Search.
  pcmci_omega.py : PCMCIOmega -- PCMCI-Omega (Gao et al., 2023),
                            semi-stationary time series whose mechanisms
                            change periodically.

PAC-PCMCI+ and SAC-PCMCI+ (EndogenousContextPCMCIplus) are in
tigramite.endogenous_contexts.
"""
from tigramite.further_methods.svarfci import SVARFCI
from tigramite.further_methods.svarrfci import SVARRFCI
from tigramite.further_methods.tsboss import TSBOSS
from tigramite.further_methods.pcmci_omega import PCMCIOmega

__all__ = ["SVARFCI", "SVARRFCI", "TSBOSS", "PCMCIOmega"]
