from typing import List, Dict, Union
import ipdb
import numpy as np
from datetime import datetime, timedelta
import dill as pkl
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from src.skynet_rets.enums import (CurrencyType, FreqType,
                                 DerivedDataTypeLevel1, DerivedDataTypeLevel2, IndexTickers, EquityTickers)
from vectorbtpro import *
import matplotlib.pyplot as plt
from src.skynet_rets import skynet_returns as srets
from importlib import reload



end_date= "2026-05"
start_date1= "2024-05"
start_date2= "2025"
version= 'prof'
currency= CurrencyType.USD
mult = 0.5

df_b = srets.PerformanceStats(
    base_curr=currency,
    freq=FreqType.M,
    start_date=None,
    end_date=end_date,
    purged_resample_pars=None,
    ret_pars=None,
    acc_pars=None,
    alpha=0.05,
    rounding=None,
    log_rets=False,
    statements_path="./data",
    correct_index_fees=True,
    correct_ac_fx=False,
    perf_fees=0.075,
    man_fees=0.0125,
    vol_scale_df_safe=False)
