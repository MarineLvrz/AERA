"""
This module implements the Adaptive Emission Reduction
Approach (AERA) developed by Terhaar et al. (2022).
The AERA iteratively calculates every 5 years CO2-fe
emissions, which allow to stabilize the global mean
temperature at a chosen temperature target, or the
aragonite saturation state at a chosen target.
"""

from aera.core import (
    get_adaptive_emissions, get_adaptive_emissions_most_stringent, run_stocktake)
from aera.targets import OmegaAragTarget, TemperatureTarget
from aera.utils import get_base_df
