from importlib import reload
from typing import List, Dict, Union
from itertools import product

import ipdb
import numpy as np
from datetime import datetime, timedelta
import dill as pkl
import pandas as pd
import warnings

warnings.filterwarnings('ignore')
import ipdb
from tqdm import tqdm
import pyfredapi as pf
from vectorbtpro import *

import src.new_returns.derived.holdings.holdings as holdings
from src.new_returns.enums import (CurrencyType, FreqType,
                                 DerivedDataTypeLevel1, DerivedDataTypeLevel2)
from src.priv_modelling import portfolio_sim as port_sim
from vectorbtpro import *
import src.priv_tmp_sigs.signalling as sig
import matplotlib.pyplot as plt
from pandas.tseries.offsets import BDay
from src.priv_sig_eval.sig_eval_helpers import SignalEval
import os


class BenchReturns:
    def __init__(
            self,
            base_curr: CurrencyType,
            freq: FreqType,
            correct_index_fees: bool = True,
            correct_ac_fx: bool = True,
            bt: bool = False
    ) -> None:
        self.freq = freq
        assert self.freq in [FreqType.B, FreqType.M]
        self.base_curr = base_curr
        self.correct_index_fees = correct_index_fees
        self.correct_ac_fx = correct_ac_fx
        assert base_curr in [CurrencyType.EUR, CurrencyType.USD], (
            f"base_curr {base_curr} must be EUR or USD"
        )
        self._df_bbg_index = None
        self._df_bbg_etf = None
        self.bt = bt
    def get_bbg_etf_columns(self) -> list:
        return ['IWDA NA Equity', 'URTH US Equity', 'SPY US Equity',
                'BRK/B US Equity', 'SPHQ US Equity', 'GLD US Equity', 'TLT US Equity',
                'TQQQ US Equity', 'QQQ US Equity']

    def get_bbg_index_columns(self) -> list:
        return ['M1WO Index', 'M1WONQ Index', 'M1WOQU Index',
                'MSDEWIN Index', 'SPXQUT Index',
                'XAUUSD Curncy', 'NQ1 Index', 'SPBDUSLT Index',
                'CHFUSD Curncy', 'USDEUR Curncy', 'EURUSD Curncy', 'JPYUSD Curncy']

    def get_bbg_etf_fix_dict(self) -> dict:
        return {'IWDA NA Equity': '2009-10', 'URTH US Equity': '2013-12',
                'SPY US Equity': '1993-01', 'BRK/B US Equity': '1996-05',
                'SPHQ US Equity': '2005-12', 'GLD US Equity': '2004-11',
               'TLT US Equity': '2002-07'
                }

    def get_bbg_index_fix_dict(self) -> dict:
        return {'M1WO Index':{'M': '1969-11', 'B': '1998-12'},
                'M1WONQ Index':{'M': '1998-11', 'B': '1998-11'},
                'M1WOQU Index':{'M': '1981-10', 'B': '1994-11'},
                'MSDEWIN Index':{'M': '1998-11', 'B': '2000-12'},
                'SPXQUT Index':{'M': '1995-01', 'B': '1995-01'},
                'XAUUSD Curncy':{'M': '1970-12', 'B': '1975-01'},
                'CHFUSD Curncy':{'M': '1970-12', 'B': '1970-12'},
                'EURUSD Curncy':{'M': '1975-01', 'B': '1975-01'},
                'USDEUR Curncy': {'M': '1975-01', 'B': '1975-01'},
                'JPYUSD Curncy':{'M': '1970-12', 'B': '1970-12'}
                }

    def get_bbg_index_fee_dict(self) -> dict:
        if self.freq == FreqType.B:
            div = 252
        elif self.freq == FreqType.M:
            div = 12
        else:
            raise NotImplementedError
        if self.bt:
            return {'M1WO Index': 0.0024/div,
                    'M1WONQ Index': 0.0024/div,
                    'M1WOQU Index':0.0024/div,
                    'MSDEWIN Index':0.0024/div,
                    'SPXQUT Index':0.0024/div,
                    'XAUUSD Curncy':0.004/div
                    }
        else:   
            return {'M1WO Index': 0,#0.0024/div,
                    'M1WONQ Index': 0,
                    'M1WOQU Index':0,
                    'MSDEWIN Index':0,#0.0024/div,
                    'SPXQUT Index':0,
                    'XAUUSD Curncy':0.004/div
                    }
    @property
    def df_bbg_index(self) -> pd.DataFrame:
        if self._df_bbg_index is None:
            self._df_bbg_index = self.get_saved_bbg_data(asset_type='index')[self.get_bbg_index_columns()]
        return self._df_bbg_index

    @property
    def df_bbg_etf(self) -> pd.DataFrame:
        if self._df_bbg_etf is None:
            self._df_bbg_etf = self.get_saved_bbg_data(asset_type='etf')[self.get_bbg_etf_columns()]
        return self._df_bbg_etf

    def get_saved_bbg_data(
            self,
            asset_type: str
    ) -> pd.DataFrame:
        if asset_type == 'index':
            field_use = 'PX_LAST'
        elif asset_type == 'etf':
            field_use = 'DAY_TO_DAY_TOT_RETURN_GROSS_DVDS'
        else:
            raise Exception(f"asset_type {asset_type} not supported, must be 'index' or 'etf'")
        df_data = pd.read_csv("./data/benches.csv")[['DATE', 'IDENTIFIER', field_use]]
        df_data.columns = ['date', 'identifier', field_use.lower()]
        df_data['date'] = pd.to_datetime(df_data['date'])
        df_data = df_data.pivot(index='date', columns='identifier', values=field_use.lower())
        df_data.index.name = 'date'
        df_data.columns.name = None
        return df_data

    def get_ac_fx(self):
        df_usdeur_rets_old = pd.read_csv("./data/EURUSD_AC.csv")[['time', 'close']]
        df_usdeur_rets_old.columns = ['date', 'EUR_USD']
        df_usdeur_rets_old['date'] = pd.to_datetime(df_usdeur_rets_old['date'].str.replace('T', ' ').str[:-6])
        df_usdeur_rets_old['EUR_USD'] = df_usdeur_rets_old['EUR_USD'].astype('float')
        df_usdeur_rets_old = df_usdeur_rets_old.set_index('date')
        match_timestamp = "16:30:00"
        df_usdeur_rets_old = df_usdeur_rets_old.loc[
            df_usdeur_rets_old.index.strftime("%H:%M:%S") == match_timestamp]
        df_usdeur_rets_old.index = pd.to_datetime(df_usdeur_rets_old.index.strftime("%Y-%m-%d"))
        return df_usdeur_rets_old
    def get_correct_ac_fx(
            self,
            df_data: pd.DataFrame
    ) -> pd.DataFrame:
        cols = ['EURUSD Curncy', 'USDEUR Curncy']
        df_ac = self.get_ac_fx().resample(self.freq.value).last()
        df_ac['USDEUR Curncy'] = 1/df_ac[['EUR_USD']]
        df_ac.columns = cols
        df_out = df_data.copy()
        df_out.loc['2024-01-02':, cols] = df_ac.loc['2024-01-02':, cols]
        return df_out

    def get_saved_bbg_index_rets(
            self,
    ) -> pd.DataFrame:
        df_data = self.df_bbg_index.copy().resample(self.freq.value).last()#.div(100)
        if self.correct_ac_fx:
            df_data = self.get_correct_ac_fx(df_data)
        for key in self.get_bbg_index_fix_dict().keys():
            fix_date = self.get_bbg_index_fix_dict()[key][self.freq.value]
            df_data.loc[:fix_date, key] = np.NaN
            # df_data.loc[:, key] = df_data.loc[:, key].loc[df_data.loc[:, key].dropna().index.min():]
            fill_ix = df_data.index[(df_data.index.to_period('m') > pd.to_datetime(fix_date).to_period('m'))]
            fill_ix = df_data.loc[fill_ix, key].loc[
                      df_data.loc[fill_ix, key].dropna().index[0]:df_data.loc[fill_ix, key
                      ].dropna().index[-1]].index
            df_data.loc[fill_ix, key] = df_data.loc[fill_ix, key].resample(self.freq.value).last().ffill()
            df_data.loc[:, key] = df_data.loc[:, key].loc[df_data.loc[:, key].dropna().index.min():]
            assert (df_data.loc[fill_ix, key].dropna().index == \
                    df_data.loc[fill_ix, key].resample(self.freq.value).last().index).all()
            df_data.loc[fill_ix, key] = df_data.loc[fill_ix, key].pct_change()
        df_out = df_data
        if self.correct_index_fees:
            for key in self.get_bbg_index_fee_dict():
                df_out.loc[:, key] = df_out.loc[:, key].sub(self.get_bbg_index_fee_dict()[key])
        return df_out

    def get_saved_bbg_etf_rets(
            self
    ) -> pd.DataFrame:
        df_data = self.df_bbg_etf.copy().resample('B').last().div(100)
        df_data = df_data.loc[df_data.apply(lambda x: x.dropna().index[0]).min():]
        fix_dict = self.get_bbg_etf_fix_dict()
        for key in fix_dict.keys():
            df_data.loc[:fix_dict[key], key] = np.NaN
            fill_ix = df_data.index[(df_data.index.to_period('m') > pd.to_datetime(fix_dict[key]).to_period('m'))]
            fill_ix = df_data.loc[fill_ix, key].loc[
                      df_data.loc[fill_ix, key].dropna().index[0]:df_data.loc[fill_ix, key
                      ].dropna().index[-1]].index
            df_data.loc[fill_ix, key] = df_data.loc[fill_ix, key].fillna(0)
            assert (df_data.loc[fill_ix, key].dropna().index == \
                    df_data.loc[fill_ix, key].index).all()
        if self.freq.value == 'M':
            df_out = []
            for col in df_data.columns:
                tmp = df_data[[col]]
                tmp = tmp.loc[tmp.dropna().index[0]: tmp.dropna().index[-1]]
                df_out.append(tmp.groupby(pd.Grouper(freq='M'))\
                              .apply(lambda x: x.fillna(0).add(1).cumprod().tail(1).sub(1))\
                              .reset_index(level=[1]).drop('date', axis=1))
            df_out = pd.concat(df_out, axis=1)
        elif self.freq.value == 'B':
            df_out = df_data
        else:
            raise NotImplementedError(f"freq {self.freq} not supported, must be 'M' or 'B'")
        return df_out

    def get_finbench_cols(
            self,
            asset_class: str
    ) -> list:
        if asset_class == 'index':
            if self.base_curr == CurrencyType.EUR:
                if self.bt:
                    raise NotImplementedError
                else:
                    return ['MSDEWIN Index']
            elif self.base_curr == CurrencyType.USD:
                if self.bt:
                    return ['M1WO Index', 'M1WONQ Index', 'M1WOQU Index', 'SPXQUT Index']
                else:
                    return ['M1WO Index']
            else:
                raise NotImplementedError
        elif asset_class == 'etf':
            if self.base_curr == CurrencyType.EUR:
                if self.bt:
                    raise NotImplementedError
                else:
                    return ['IWDA NA Equity', 'SPY US Equity', 'BRK/B US Equity']
            elif self.base_curr == CurrencyType.USD:
                if self.bt:
                    return ['URTH US Equity', 'SPY US Equity', 'BRK/B US Equity', 'SPHQ US Equity']
                else:
                    return ['URTH US Equity', 'SPY US Equity', 'BRK/B US Equity']
            else:
                raise NotImplementedError
        elif asset_class == 'fx':
            return ['CHFUSD Curncy', 'USDEUR Curncy',
                    'EURUSD Curncy', 'JPYUSD Curncy']
        else:
            raise NotImplementedError

    def get_finbench_colnames(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'etf':
            if self.bt:
                return [f'MSCIW_{self.base_curr.value}', f'SPY_{self.base_curr.value}', 
                f'BRKB_{self.base_curr.value}', f'SPYQ_{self.base_curr.value}']
            else:
                return [f'MSCIW_{self.base_curr.value}', f'SPY_{self.base_curr.value}',
                        f'BRKB_{self.base_curr.value}']
        elif asset_class == 'index':
            if self.bt:
                return [f'MSCIW_{self.base_curr.value}_fill', f'MSCIWNQ_{self.base_curr.value}', 
                f'MSCIWQU_{self.base_curr.value}', f'SPYQ_{self.base_curr.value}_fill']
            else:
                return [f'MSCIW_{self.base_curr.value}_fill']

    def get_indexfill_cols(
            self
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if self.bt:
            return [(f'MSCIW_{self.base_curr.value}', f'MSCIW_{self.base_curr.value}_fill'),
            (f'SPYQ_{self.base_curr.value}', f'SPYQ_{self.base_curr.value}_fill')]
        else:
            return [(f'MSCIW_{self.base_curr.value}', f'MSCIW_{self.base_curr.value}_fill')]


    def get_fxconv_cols(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'index':
            if self.bt:
                raise NotImplementedError
                # return [f'M1WO_{self.base_curr.value}', f'M1WONQ_{self.base_curr.value}', 
                # f'M1WOQU_{self.base_curr.value}', f'SPXQUT_{self.base_curr.value}']
            else:
                return None
        elif asset_class == 'etf':
            if self.bt:
                raise NotImplementedError
                # return [f'SPY_{self.base_curr.value}', f'SPHQ_{self.base_curr.value}',
                #  f'BRKB_{self.base_curr.value}']
            else:
                return [f'SPY_{self.base_curr.value}', f'BRKB_{self.base_curr.value}']
        else:
            raise NotImplementedError

    def convert_fx(
            self,
            df_data: pd.DataFrame,
            df_fx: pd.DataFrame,
            cols: list
    ) -> pd.DataFrame:
        df_out = df_data.copy()
        assert df_fx.columns.shape[0] == 1, "df_fx must have one column"
        for col in cols:
            tmp = df_out.loc[:, [col]].join(df_fx, how='outer')
            tmp = tmp.loc[tmp.dropna().index[0]:tmp.dropna().index[-1], :]
            assert (tmp.dropna().index == \
                    tmp.resample(self.freq.value).last().index).all()
            tmp = tmp.apply(lambda x: x.add(1).mul(tmp[df_fx.columns[0]].add(1)).sub(1) if x.name not in [
                df_fx.columns[0]] else x, axis=0).drop(df_fx.columns[0], axis=1)
            df_out.loc[:, col] = tmp
        return df_out



    def get_bench_rets_fin(self) -> pd.DataFrame:
        df_etf = self.get_saved_bbg_etf_rets()[self.get_finbench_cols('etf')]
        df_etf.columns = self.get_finbench_colnames(asset_class='etf')
        df_index = self.get_saved_bbg_index_rets()[self.get_finbench_cols('index')]
        df_index.columns = self.get_finbench_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            if self.get_fxconv_cols('etf') is not None:
                df_etf = self.convert_fx(df_data=df_etf,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                         cols=self.get_fxconv_cols('etf'))
            if self.get_fxconv_cols('index') is not None:
                df_index = self.convert_fx(df_data=df_index,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                           cols=self.get_fxconv_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols():
            df_etf.loc[:, pair[0]] = df_etf.loc[:, pair[0]].fillna(df_index.loc[:, pair[1]])
        return df_etf



    def get_bench_rets_bt(self) -> pd.DataFrame:
        ipdb.set_trace()
        df_etf = self.get_saved_bbg_etf_rets()[self.get_finbench_cols('etf')]
        df_etf.columns = self.get_finbench_colnames(asset_class='etf')
        df_index = self.get_saved_bbg_index_rets()[self.get_finbench_cols('index')]
        df_index.columns = self.get_finbench_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            raise NotImplementedError
            # if self.get_fxconv_cols('etf') is not None:
            #     df_etf = self.convert_fx(df_data=df_etf,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                              cols=self.get_fxconv_cols('etf'))
            # if self.get_fxconv_cols('index') is not None:
            #     df_index = self.convert_fx(df_data=df_index,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                                cols=self.get_fxconv_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols():
            df_etf.loc[:, pair[0]] = df_etf.loc[:, pair[0]].fillna(df_index.loc[:, pair[1]])
        for col in df_index.columns[~df_index.columns.str.endswith('_fill')]:
            if col not in df_etf.columns:
                df_etf.loc[:, col] = df_index.loc[:, col]
        return df_etf


class SafeReturns(BenchReturns):
    def __init__(
            self,
            base_curr: CurrencyType,
            freq: FreqType,
            correct_index_fees: bool = True,
            correct_ac_fx: bool = True,
            bt: bool = False
    ) -> None:
        super().__init__(base_curr=base_curr, freq=freq, correct_index_fees=correct_index_fees,
                         correct_ac_fx=correct_ac_fx, bt=bt)
        self.base_curr = base_curr
        self.freq = freq
        self.correct_index_fees = correct_index_fees
        self.correct_ac_fx = correct_ac_fx
        assert base_curr in [CurrencyType.EUR, CurrencyType.USD], (
            f"base_curr {base_curr} must be EUR or USD"
        )
        assert freq in [FreqType.B, FreqType.M], (
            f"freq {freq} must be B or M"
        )

    def get_fxconv_eur_safe_cols(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'index':
            return [f'jpyusd_{self.base_curr.value}', f'gld_{self.base_curr.value}_fill',
                    f'chfusd_{self.base_curr.value}']
        elif asset_class == 'etf':
            return [f'gld_{self.base_curr.value}', f'tlt_{self.base_curr.value}']
        else:
            raise NotImplementedError

    def get_safe_cols(
            self,
            asset_class: str
    ) -> list:
        if asset_class == 'index':
            if self.base_curr == CurrencyType.EUR:
                return ['JPYUSD Curncy', 'XAUUSD Curncy',
                        'USDEUR Curncy', 'CHFUSD Curncy']
            elif self.base_curr == CurrencyType.USD:
                return ['JPYUSD Curncy', 'XAUUSD Curncy',
                        'EURUSD Curncy', 'CHFUSD Curncy']
            else:
                raise NotImplementedError
        elif asset_class == 'etf':
            return ['GLD US Equity', 'TLT US Equity']
        else:
            raise NotImplementedError

    def get_safe_colnames(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'etf':
            return [f'gld_{self.base_curr.value}', f'tlt_{self.base_curr.value}']
        elif asset_class == 'index':
            if self.base_curr == CurrencyType.EUR:
                return [f'jpyusd_{self.base_curr.value}', f'gld_{self.base_curr.value}_fill',
                        f'usdeur_{self.base_curr.value}', f'chfusd_{self.base_curr.value}']
            elif self.base_curr == CurrencyType.USD:
                return [f'jpyusd_{self.base_curr.value}', f'gld_{self.base_curr.value}_fill',
                        f'eurusd_{self.base_curr.value}', f'chfusd_{self.base_curr.value}']
            else:
                raise NotImplementedError

    def get_indexfill_cols_safe(self) -> list:
        return [(f'gld_{self.base_curr.value}', f'gld_{self.base_curr.value}_fill')]

    def get_safe_rets_fin(self) -> pd.DataFrame:

        df_etf = self.get_saved_bbg_etf_rets()[self.get_safe_cols('etf')]
        df_etf.columns = self.get_safe_colnames(asset_class='etf')
        df_index = self.get_saved_bbg_index_rets()[self.get_safe_cols('index')]
        df_index.columns = self.get_safe_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            if self.get_fxconv_eur_safe_cols('etf') is not None:
                df_etf = self.convert_fx(df_data=df_etf,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                         cols=self.get_fxconv_eur_safe_cols('etf'))
            if self.get_fxconv_eur_safe_cols('index') is not None:
                df_index = self.convert_fx(df_data=df_index,
                                           df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                           cols=self.get_fxconv_eur_safe_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols_safe():
            tmp = df_etf.loc[:, [pair[0]]].join(df_index.loc[:, pair[1]], how='outer')
            tmp.loc[:, pair[0]] = tmp.loc[:, pair[0]].fillna(tmp.loc[:, pair[1]])
            df_etf.loc[:, pair[0]] = tmp.loc[:, pair[0]]
            df_index = df_index.drop(columns=pair[1])
        return df_etf.join(df_index, how='outer')

    def get_safe_rets_bt(self) -> pd.DataFrame:
        ipdb.set_trace()

        df_etf = self.get_saved_bbg_etf_rets()[self.get_safe_cols('etf')]
        df_etf.columns = self.get_safe_colnames(asset_class='etf')
        df_index = self.get_saved_bbg_index_rets()[self.get_safe_cols('index')]
        df_index.columns = self.get_safe_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            raise NotImplementedError
            # if self.get_fxconv_eur_safe_cols('etf') is not None:
            #     df_etf = self.convert_fx(df_data=df_etf,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                              cols=self.get_fxconv_eur_safe_cols('etf'))
            # if self.get_fxconv_eur_safe_cols('index') is not None:
            #     df_index = self.convert_fx(df_data=df_index,
            #                                df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                                cols=self.get_fxconv_eur_safe_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass

        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols_safe():
            tmp = df_etf.loc[:, [pair[0]]].join(df_index.loc[:, pair[1]], how='outer')
            tmp.loc[:, pair[0]] = tmp.loc[:, pair[0]].fillna(tmp.loc[:, pair[1]])
            df_etf.loc[:, pair[0]] = tmp.loc[:, pair[0]]
            df_index = df_index.drop(columns=pair[1])
        return df_etf.join(df_index, how='outer')


    def convert_b_freq(
            self,
            freq: FreqType
    ) -> int:
        if freq == FreqType.M:
            mul = 1 / 252 * 12
        elif freq == FreqType.W:
            mul = 1 / 252 * 52
        elif freq == FreqType.B:
            mul = 1
        else:
            raise ValueError('freq of the timeseries not allowed')
        return mul

    def get_hist_roll_vol(
            self,
            df_rets: pd.DataFrame,
            freq: FreqType,
            emv_window_days: int
    ) -> pd.DataFrame:
        emv_window = int(np.ceil(emv_window_days * self.convert_b_freq(freq)))
        if freq == FreqType.B:
            ret_obs_per_year = 252
        elif freq == FreqType.M:
            ret_obs_per_year = 12
        elif freq == FreqType.W:
            ret_obs_per_year = 52
        else:
            raise ValueError(f"Frequency {freq} not supported")
        input_df = df_rets.copy(deep=True)
        return input_df.apply(lambda x: x[x.dropna().index[0]:]
                              .ewm(span=emv_window, min_periods=emv_window).std() * np.sqrt(ret_obs_per_year))

    def get_scaling_factors(
            self,
            df_rets: pd.DataFrame,
            freq: FreqType,
            emv_window_days: int,
            max_vol_scale: float,
            median_vol: bool
    ) -> pd.DataFrame:
        df_vols = self.get_hist_roll_vol(df_rets=df_rets, freq=freq, emv_window_days=emv_window_days).dropna()
        df_vols.columns = df_vols.columns + '_scaling'
        if median_vol:
            df_vols_out = df_vols.expanding().median() / df_vols
        else:
            df_vols_out = df_vols.expanding().mean() / df_vols
        def f(x):
            x[x >= 1] = max_vol_scale
            return x
        if max_vol_scale is not None:
            return df_vols_out.apply(lambda x: f(x[x.dropna().index[0]:]))
        else:
            return df_vols_out

    def get_df_safe_fin(
            self,
            vol_scale_df_safe: bool
    ) -> pd.DataFrame:
        df_safe = self.get_safe_rets_fin()
        if vol_scale_df_safe:
            scaling_factors = self.get_scaling_factors(df_safe, freq=self.freq, emv_window_days=10,
                                                       max_vol_scale=1, median_vol=False).shift(1)
            for col in df_safe.columns:
                df_safe[col] = df_safe[col] * scaling_factors[col + '_scaling']
        df_safe = df_safe.loc[df_safe.dropna().index[0]:]
        return df_safe

class AllReturns(SafeReturns):
    def __init__(
            self,
            base_curr: CurrencyType,
            freq: FreqType,
            save_str0: str,
            combi: list[tuple[float, float, float, float, float]],
            correct_index_fees: bool = True,
            correct_ac_fx: bool = True,
            perf_fees: float = 0.075,
            man_fees: float = 0.0125,
            vol_scale_df_safe: bool = False,
    ) -> None:
        super().__init__(base_curr=base_curr, freq=freq, correct_index_fees=correct_index_fees)
        self.base_curr = base_curr
        self.freq = freq
        self.correct_index_fees = correct_index_fees
        self.correct_ac_fx = correct_ac_fx
        self.perf_fees = perf_fees
        self.man_fees = man_fees
        self.save_str0 = save_str0
        self.combi = combi
        self.vol_scale_df_safe = vol_scale_df_safe

        self._pfs = None
        self._bt_rets = None
        self._allocations = None
        self._df_safe = None
        self._df_bench = None
        self._live_rets = None


    @property
    def pfs(self):
        if self._pfs is None:
            self._pfs = self.open_pkl()
            return self._pfs
        else:
            return self._pfs

    def open_pkl(
            self
    ) -> tuple[list[vbt.portfolio.base.Portfolio], list[vbt.portfolio.base.Portfolio]]:
        with open(
                (
                        f"{self.save_str0}.pkl"),
                'rb') as f:
            pfs = pkl.load(f)
        with open(
                (
                        f"./{self.save_str0}_2019.pkl"),
                'rb') as f:
            pfs2 = pkl.load(f)
        return pfs, pfs2

    @property
    def bt_rets(self) -> pd.DataFrame:
        if self._bt_rets is None:
            self._bt_rets = self.get_bt_rets()
            return self._bt_rets
        else:
            return self._bt_rets

    def get_bt_rets_usd(
            self,
    ) -> pd.DataFrame:
        ret_list = []
        for pf in self.pfs:
            df_rets = pd.concat([i.returns for i in pf])
            df_rets.index = df_rets.index.tz_localize(None)
            ret_list.append(df_rets.iloc[1:].to_frame())
        return pd.concat([ret_list[0]['2005':'2021'], ret_list[1]['2022':]])

    def get_bt_rets(
            self,
    ) -> pd.DataFrame:
        if self.base_curr == CurrencyType.USD:
            return self.get_bt_rets_usd()
        elif self.base_curr == CurrencyType.EUR:
            ipdb.set_trace()
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")

    @property
    def allocations(self) -> pd.DataFrame:
        if self._allocations is None:
            self._allocations = self.get_allocations()
            return self._allocations
        else:
            return self._allocations

    @property
    def df_safe(self) -> pd.DataFrame:
        if self._df_safe is None:
            self._df_safe = self.get_df_safe_fin(vol_scale_df_safe=self.vol_scale_df_safe)
            return self._df_safe
        else:
            return self._df_safe

    @property
    def df_bench(self) -> pd.DataFrame:
        if self._df_bench is None:
            self._df_bench = self.get_bench_rets_fin()
            return self._df_bench
        else:
            return self._df_bench

    def get_allocations(
            self,
    ) -> pd.DataFrame:
        allocation_list = []
        for pf in self.pfs:
            allocations = pd.concat([i.allocations for i in pf])
            allocations.index = allocations.index.tz_localize(None)
            allocation_list.append(allocations)
        return pd.concat([allocation_list[0]['2005':'2021'], allocation_list[1]['2022':]])

    @property
    def live_rets(self) -> pd.DataFrame:
        if self._live_rets is None:
            self._live_rets = self.get_live_rets()
            return self._live_rets
        else:
            return self._live_rets

    def get_live_rets(
            self,
    ) -> pd.DataFrame:
        if self.freq == FreqType.B:
            return self.get_live_rets_b()
        elif self.freq == FreqType.M:
            return self.get_live_rets_m()
        else:
            raise ValueError(f"Frequency {self.freq} not supported")

    def get_live_rets_b(
            self,
    ) -> pd.DataFrame:
        if self.base_curr == CurrencyType.EUR:
            return self.get_live_rets_eur_b()
        elif self.base_curr == CurrencyType.USD:
            return self.get_live_rets_usd_b()
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")

    def get_live_rets_m(
            self,
    ) -> pd.DataFrame:
        if self.base_curr == CurrencyType.EUR:
            return self.get_live_rets_eur_m()
        elif self.base_curr == CurrencyType.USD:
            return self.get_live_rets_usd_m()
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")

    def get_live_rets_usd_b(
            self,
    ) -> pd.DataFrame:
        df = self.get_live_rets_eur_b()
        df = self.convert_fx(df,
                        df_fx=self.get_saved_bbg_index_rets()[['EURUSD Curncy']],
                        cols=['Argan Net EUR']
                        )
        df.columns = ['Argan Net USD']
        return df

    def get_live_rets_eur_b(
            self,
    ) -> pd.DataFrame:
        df = pd.read_excel("./data/argan.xlsx")
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        df.index.name = 'date'
        df = df.div(100)
        df.columns = ['Argan Net EUR']
        df['M'] = df['Argan Net EUR'].groupby(pd.Grouper(freq='M')) \
            .apply(lambda x: x.fillna(0).add(1).cumprod().tail(1).sub(1)) \
            .reset_index(level=[1]).drop('date', axis=1)
        df['Mnet'] = df['M'].sub(self.man_fees/12)
        df['Mnet'].loc[df['Mnet']>0] = df['Mnet'].loc[df['Mnet']>0].mul(1-self.perf_fees)
        df['fee'] = df['M']- df['Mnet']
        df['Argan Net EUR'] = df['Argan Net EUR'] - df['fee'].fillna(0)
        df = df.drop(columns=['M', 'Mnet', 'fee'])
        assert (df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1)).add(1).cumprod().tail(1).iloc[0, 0] <= \
                df.add(1).cumprod().tail(1).iloc[0,0] + 0.00001).all().all()
        assert (df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1)).add(1).cumprod().tail(1).iloc[0, 0] >= \
                df.add(1).cumprod().tail(1).iloc[0, 0] - 0.00001).all().all()
        df = df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1))
        #TODO: eerst naar USD converteren, dan naar EUR met USD AC en dan vergelijke
        return df

    def get_live_rets_eur_m(
            self,
    ) -> pd.DataFrame:
        live_rets_eur = [(9.6658607 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (11.8323096 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (-4.0058474 - (self.man_fees*100 / 12)),
                         (-0.5836426 - (self.man_fees*100 / 12)),
                         (-0.8307866 - (self.man_fees*100 / 12)),
                         (0.69 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (7.52 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (2.91 - (self.man_fees*100 / 12)) * (1 - self.perf_fees)]
        argan_net_eur_m = live_rets_eur + [0.18, -0.03, -4.68, -3.98, 
        7.15, 3.54, 2.57, -0.33, 7.01, 6.5, -0.78, -1.93, 1.90, -1.54, -7.81, 14.79, 10.58]
        df_argan = pd.DataFrame(argan_net_eur_m,
                                index=pd.date_range(start='2024-05', freq='M', end='2026-06'),
                                columns=['Argan Net EUR'])
        return df_argan.div(100)

    def get_live_rets_usd_m(
            self,
    ) -> pd.DataFrame:
        live_rets_usd = [(11.54 - (self.man_fees *100/ 12)) * (1 - self.perf_fees),
                         (10.44 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (-3 - (self.man_fees / 12)),
                         (1.45 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (-0.04 - (self.man_fees / 12)),
                         (-1.59 - (self.man_fees / 12)),
                         (4.5 - (self.man_fees*100 / 12)) * (1 - self.perf_fees),
                         (0.81 - (self.man_fees*100 / 12)) * (1 - self.perf_fees)]
        usdeur_m = [np.NaN, np.NaN, np.NaN, np.NaN, np.NaN, np.NaN, np.NaN, np.NaN, 0.4772993, 0.043, 3.87, 5.24, -0.13,
                    3.4,
                    -2.5, 2.27, 0.38, -1.77, 0.55, 1.20, 1.29, -0.75, -2.41, 1.81, -0.86]
        df_argan = pd.DataFrame([self.get_live_rets_eur_m().mul(100).iloc[:, 0].values, usdeur_m],
                                columns=pd.date_range(start='2024-05', freq='M', end='2026-06'),
                                index=['Argan Net EUR', 'EURUSD']).T
        df_argan = df_argan / 100
        df_argan['Argan Net USD'] = (df_argan['Argan Net EUR'].add(1) * df_argan['EURUSD'].add(1)) - 1
        df_argan.loc['2024-05-31':'2024-12-31 ', 'Argan Net USD'] = live_rets_usd
        df_argan.loc['2024-05-31':'2024-12-31 ', 'Argan Net USD'] = df_argan.loc['2024-05-31':'2024-12-31 ',
                                                                    'Argan Net USD'] / 100

        return df_argan[['Argan Net USD']]


class LiveStatements:
    def __init__(
            self,
            base_curr: CurrencyType,
            freq: FreqType,
            statements_path: str,
            start_date: str,
            end_date: str,
    ) -> None:
        self.statements_path = statements_path
        self.base_curr = base_curr
        self.freq = freq
        self._live_statements = None
        self.start_date = start_date
        self.end_date = end_date
        assert pd.to_datetime(start_date) >= pd.to_datetime("2024-07-01"), "Start date must be after 2024-07-01"
        assert os.path.exists(statements_path), "Statements path does not exist"
        assert pd.to_datetime(start_date) <= pd.to_datetime(end_date), "Start date must be before end date"
    
    @property
    def live_statements(self) -> pd.DataFrame:
        if self._live_statements is None:
            self._live_statements = self.get_live_statements()
            return self._live_statements
        else:
            return self._live_statements

    def get_df_exposure(
            self,
            sections: dict
    ) -> pd.DataFrame:
        ipdb.set_trace()
        # Access specific section like: sections['Open Positions']
        # df_out = pd.DataFrame(index=[pd.to_datetime(date_key)],
        #                         columns=['gross'],
        #                         data=[df.iloc[:, 9].sum()])
        # if 'TQQQ' in df.loc[:, 1].values:
        #     df.loc[df.loc[:, 1]== 'TQQQ', 9]  = df.loc[df.loc[:, 1]== 'TQQQ', 9]*3
        # elif 'QQQ3' in df.loc[:, 1].values:
        #     df.loc[df.loc[:, 1] == 'QQQ3', 9] = df.loc[df.loc[:, 1] == 'QQQ3', 9] * 3
        # else:
        #     assert df.iloc[:, 9].sum() <=1
        # df_out['net']= df.iloc[:, 9].sum()
        # csv_dict.append(df_out)
        
    def get_df_net_lv(
            self,
            sections: dict,
            date: pd.Timestamp
    ) -> pd.DataFrame:
        tmp = sections['Change in NAV']
        tmp.set_index('Field Name', inplace=True)
        df_net_lv = pd.DataFrame(index=[date], columns=['net_lv'],
                                 data=[tmp.loc['Ending Value', 'Field Value']])
        df_net_lv['net_lv'] = df_net_lv['net_lv'].astype(float)
        return df_net_lv

    def get_df_portfolio(
            self,
            sections: dict        
    ) -> pd.DataFrame:
        ipdb.set_trace()

    def get_portfolio_alloc_stats(
            self,
            sections: dict
    ) -> pd.DataFrame:
        ipdb.set_trace()

    def _parse_ibkr_csv(self, filepath: str) -> dict:
        """
        Parse IBKR CSV statement file which contains multiple sections.
        IBKR format: First column is section name, second column is row type (Header/Data/Total/etc.)
        Returns a dictionary where keys are section names and values are DataFrames.
        """
        import csv
        
        sections = {}
        
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.reader(f)
            
            # Group rows by section (first column)
            section_rows = {}
            
            for row in reader:
                # Skip completely empty rows
                if not row or all(cell.strip() == '' for cell in row):
                    continue
                
                # First column is the section name
                section_name = row[0].strip() if row else ''
                
                if not section_name:
                    continue
                
                # Add row to the appropriate section
                if section_name not in section_rows:
                    section_rows[section_name] = []
                section_rows[section_name].append(row)
        
        # Now process each section
        for section_name, rows in section_rows.items():
            if not rows:
                continue
            
            # Find header rows (second column == 'Header')
            header_rows = [r for r in rows if len(r) > 1 and r[1].strip() == 'Header']
            # Find data rows (second column == 'Data')
            data_rows = [r for r in rows if len(r) > 1 and r[1].strip() == 'Data']
            
            if header_rows and data_rows:
                # Use the first header row as column names (skip first two columns: section name and type)
                header = header_rows[0][2:]  # Skip section name and 'Header' columns
                
                # Extract data (skip first two columns: section name and 'Data')
                data = [r[2:] for r in data_rows]
                
                # Ensure all rows have the same length as header
                max_cols = len(header)
                padded_data = []
                for row in data:
                    if len(row) < max_cols:
                        padded_row = row + [''] * (max_cols - len(row))
                    elif len(row) > max_cols:
                        padded_row = row[:max_cols]
                    else:
                        padded_row = row
                    padded_data.append(padded_row)
                
                try:
                    df = pd.DataFrame(padded_data, columns=header)
                    sections[section_name] = df
                    print(f"  Section '{section_name}': {len(df)} rows, {len(df.columns)} columns")
                except Exception as e:
                    print(f"  Warning: Could not create DataFrame for section '{section_name}': {e}")
            else:
                # Handle sections without clear Header/Data structure
                if len(rows) > 1:
                    # Use first row as header, rest as data
                    max_cols = max(len(r) for r in rows)
                    padded_rows = []
                    for row in rows:
                        if len(row) < max_cols:
                            padded_row = row + [''] * (max_cols - len(row))
                        else:
                            padded_row = row
                        padded_rows.append(padded_row)
                    
                    try:
                        df = pd.DataFrame(padded_rows[1:], columns=padded_rows[0])
                        sections[section_name] = df
                        print(f"  Section '{section_name}': {len(df)} rows (no Header/Data structure)")
                    except Exception as e:
                        print(f"  Warning: Could not create DataFrame for section '{section_name}': {e}")
        
        print(f"Total sections parsed: {len(sections)}")
        print(f"Sections found: {list(sections.keys())}")
        return sections

    def open_statements_(
            self,
            fund_name: str,
    ) -> pd.DataFrame:
        if fund_name == 'kurosh':
            name = 'U14828281'
        elif fund_name == 'argan':
            name = 'U16470719'
        else:
            raise ValueError(f"Fund name {fund_name} not supported")
        statements_path = f"{self.statements_path}/statements_{fund_name}"	
        start = pd.to_datetime(self.start_date)
        end = pd.to_datetime(self.end_date)
        date_range = pd.date_range(start=start, end=end, freq='D')
        out_dict = {}
        # out_dict['exposure'] = pd.DataFrame()
        out_dict['net_lv'] = []
        # out_dict['portfolio'] = pd.DataFrame()
        # out_dict['portfolio_alloc_stats'] = pd.DataFrame()
        for date in date_range:
        # Format: ibkr_rebal_YYYY-MM-DD_mid.csv
            date_key = date.strftime('%Y%m%d')
            filename = f"{name}_{date_key}.csv"
            filepath = f"{statements_path}/{filename}"
            if os.path.exists(filepath):
                try:
                    # Parse IBKR multi-section CSV file
                    sections = self._parse_ibkr_csv(filepath)
                    # self.get_df_exposure(sections)
                    out_dict['net_lv'].append(self.get_df_net_lv(sections, date))
                    # self.get_df_portfolio(sections)
                    # self.get_portfolio_alloc_stats(sections)

                    print(f"Loaded: {filename}")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        out_dict['net_lv'] = pd.concat(out_dict['net_lv'])
        if out_dict[list(out_dict.keys())[0]].empty:
            print(f"No CSV files found in date range {self.start_date} to {self.end_date}")
        else:
            print(f"Total files loaded: {len(out_dict[list(out_dict.keys())[0]])}")
        return out_dict

    
    def get_live_statements(
            self,
            field_name: str
    ) -> pd.DataFrame:
        df_kurosh= self.open_statements_('kurosh')
        df_argan = self.open_statements_('argan')
        return pd.concat([df_kurosh[field_name], df_argan[field_name]]).div(1000)
    
    # def get_exposures(
    #         self,
    # ) -> pd.DataFrame:
    #     if self.freq == FreqType.B:
    #         return self.get_daily_exposures()
    #     elif self.freq == FreqType.M:
    #         return self.get_monthly_exposures()
    #     else:
    #         raise ValueError(f"Frequency {self.freq} not supported")
    
    # def get_daily_exposures(
    #         self,
    # ) -> pd.DataFrame:
    #     ipdb.set_trace()

    # def get_monthly_exposures(
    #         self,
    # ) -> pd.DataFrame:
    #     ipdb.set_trace()

    def get_net_liquidating_value(
            self,
    ) -> pd.DataFrame:
        if self.freq == FreqType.B:
            return self.get_daily_net_lv()
        elif self.freq == FreqType.M:
            return self.get_monthly_net_lv()
        else:
            raise ValueError(f"Frequency {self.freq} not supported")

    def get_daily_net_lv(
            self,
    ) -> pd.DataFrame:
        if self.base_curr == CurrencyType.EUR:
            return self.get_daily_net_lv_eur()
        elif self.base_curr == CurrencyType.USD:
            return self.get_daily_net_lv_usd()
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")

    def get_daily_net_lv_eur(
            self,
    ) -> pd.DataFrame:
        return self.get_live_statements('net_lv')

    def get_daily_net_lv_usd(
            self,
    ) -> pd.DataFrame:
        df_eur = self.get_live_statements('net_lv')
        df_fx = BenchReturns(base_curr=CurrencyType.USD,
                             freq=FreqType.B,
                             correct_index_fees=True,
                             correct_ac_fx=False)
        df_fx = df_fx.get_saved_bbg_data('index')['EURUSD Curncy']\
            .resample('B').ffill().dropna()
        df_out = df_eur.join(df_fx, how='outer')
        df_out =df_out.loc[df_out.dropna().index[0]:df_out.dropna().index[-1], :]
        assert (df_out.dropna().index == df_out.index).all()
        df_out = df_out.apply(lambda x: x.mul(df_out['EURUSD Curncy']) if x.name not in [
                'EURUSD Curncy'] else x, axis=0).drop('EURUSD Curncy', axis=1)
        return df_out

    def get_monthly_net_lv(
            self,
    ) -> pd.DataFrame:
        df_out = self.get_daily_net_lv()
        return df_out.resample('M').last().ffill()


class PerformanceStats(SignalEval):
    def __init__(
            self,
            base_curr: CurrencyType,
            freq: FreqType,
            start_date: str = "2024-07",
            end_date: str = "2025-10",
            purged_resample_pars: dict = None,
            ret_pars: dict = None,
            acc_pars: dict = None,
            alpha: float = 0.05,
            rounding: int = None,
            log_rets: bool = False,
            statements_path: str = "./data",
            correct_index_fees: bool = True,
            correct_ac_fx: bool = True,
            perf_fees: float = 0.075,
            man_fees: float = 0.0125,
            vol_scale_df_safe: bool = False,
            rf_rets: bool = False
    ) -> None:
        self._all_returns_obj = None
        self.base_curr = base_curr
        self.vol_scale_df_safe = vol_scale_df_safe
        self.correct_index_fees = correct_index_fees
        self.correct_ac_fx = correct_ac_fx
        self.perf_fees = perf_fees
        self.man_fees = man_fees
        self.freqtype = freq
        self.start_date = start_date
        self.combi = [(0.1, 0.6, 0.0, 0.15, 0.15)]
        self.end_date = end_date
        self.rf_rets = rf_rets
        self._df_rf_rets_tmp = None
        self._df_rets_bench_tmp = None
        self._df_rets_tmp = None

        super().__init__(
            df_rets=self.df_rets_tmp, 
            df_rets_bench=self.df_rets_bench_tmp, 
            df_rf_rets=self.df_rf_rets_tmp, 
            freq=self.freqtype.value,
            purged_resample_pars=purged_resample_pars,
            ret_pars=ret_pars,
            acc_pars=acc_pars,
            alpha=alpha,
            rounding=rounding,
            log_rets=log_rets)
        
        
        self.statements_path = statements_path
        self._statements_obj = None

    @property
    def df_rets_tmp(self):
        #TODO: bt returns toevoegen
        # TODO: vermogensbeheerder returns toevoegen
        if self._df_rets_tmp is None:
            self._df_rets_tmp = self.all_returns_obj.get_live_rets()
            df_others = self.all_returns_obj.get_bench_rets_fin()
            if self.base_curr == CurrencyType.USD:
                self._df_rets_tmp = self._df_rets_tmp.join(
                    df_others[['SPY_USD','MSCIW_USD']], how='outer')[self.start_date:self.end_date]
            elif self.base_curr == CurrencyType.EUR:
                self._df_rets_tmp = self._df_rets_tmp.join(
                    df_others[['MSCIW_EUR']], how='outer')[self.start_date:self.end_date]
            else:
                raise ValueError(f"Base currency {self.base_curr} not supported")
            return self._df_rets_tmp
        else:
            return self._df_rets_tmp

    @property
    def df_rets_bench_tmp(self):
        if self._df_rets_bench_tmp is None:
            self._df_rets_bench_tmp = self.all_returns_obj.get_bench_rets_fin()[self.start_date:self.end_date]
            return self._df_rets_bench_tmp.loc[:, [f'MSCIW_{self.base_curr.value}']]\
                .rename(columns={f'MSCIW_{self.base_curr.value}': 'bench_col'})
        else:
            return self._df_rets_bench_tmp

    @property
    def df_rf_rets_tmp(self):
        if self._df_rf_rets_tmp is None:
            if self.rf_rets:
                raise NotImplementedError
            else:
                df_rf = pd.DataFrame(index = self.df_rets_tmp.index,
                                     columns = ['rf_rets'])
                self._df_rf_rets_tmp = df_rf.fillna(0)[self.start_date:self.end_date]
                return self._df_rf_rets_tmp
        else:
            return self._df_rf_rets_tmp

    @property
    def statements_obj(self):
        if self._statements_obj is None:
            self._statements_obj = LiveStatements(
                base_curr=self.base_curr, freq=self.freqtype, 
                end_date=self.end_date, start_date="2024-05-01",
                statements_path=self.statements_path)
            return self._statements_obj 
        else:
            return self._statements_obj

    def get_save_str0(self):
        return '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n'

    @property
    def all_returns_obj(self):
        if self._all_returns_obj is None:
            self._all_returns_obj = AllReturns(
                base_curr=self.base_curr, freq=self.freqtype, 
                save_str0=self.get_save_str0(), combi=self.combi,
                correct_index_fees=self.correct_index_fees,
                correct_ac_fx=self.correct_ac_fx,
                perf_fees=self.perf_fees, man_fees=self.man_fees, vol_scale_df_safe=self.vol_scale_df_safe)
            return self._all_returns_obj
        else:
            return self._all_returns_obj

    def get_statement_stats(
        self,
    ) -> pd.DataFrame:
        # ipdb.set_trace()
        return self.statements_obj.get_net_liquidating_value()
        # self.statements_obj.get_daily_net_lv()
        # self.statements_obj.get_daily_net_lv_usd()
        # self.statements_obj.get_monthly_net_lv()
        # ipdb.set_trace()

    def get_vbt_performance(
        self,
        dfs: List[pd.DataFrame], 
        window: int,
        df_bench: pd.DataFrame, 
        freq: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        df_out = []
        df_rolling_alpha = []
        df_rolling_beta = []
        df_rolling_rets = []
        df_rolling_sharpe = []
        if freq == 'B':
            year_freq = '252B'
        elif freq == 'M':
            year_freq = '12M'
        else:
            raise ValueError('freq not supported')
        for df in dfs + [df_bench]:
            df_tmp = df.vbt.returns(freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).stats().to_frame()
            if df.columns[0] != df_bench.columns[0]:
                df_beta = df.join(df_bench)
                df_tmp.loc['beta', :] = df_beta.iloc[:, 0].vbt.returns(
                    freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).beta(bm_returns=df_beta.iloc[:, 1])
                df_tmp.loc['alpha', :] = df_beta.iloc[:, 0].vbt.returns(
                    freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).alpha(bm_returns=df_beta.iloc[:, 1])
                df_rolling_beta.append(df_beta.iloc[:, 0].to_frame().vbt.returns(
                    freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)) \
                                       .rolling_beta(bm_returns=df_beta.iloc[:, 1].to_frame(),
                                                     window=window))  # .plot(title='Beta')
                df_rolling_alpha.append(df_beta.iloc[:, 0].to_frame().vbt.returns(
                    freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)) \
                                        .rolling_alpha(bm_returns=df_beta.iloc[:, 1].to_frame(),
                                                       window=window))  # .plot(title='Alpha')
            df_rolling_sharpe.append(df.vbt.returns(
                freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).rolling_sharpe_ratio(
                window=window))  # .plot(title='SR')
            df_rolling_rets.append(df.vbt.returns(
                freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).rolling_annualized(
                window=window))  # .plot(title='SR')
            df_tmp.columns = [df.columns[0]]
            df_tmp.loc['max_ret', :] = df.max()
            df_tmp.loc['min_ret', :] = df.min()
            df_tmp.loc['win_ratio', :] = df[df > 0].count() / df.count()
            df_tmp.loc['SR_std', :] = df.vbt.returns(
                freq=freq, year_freq=year_freq, defaults=dict(risk_free=0)).sharpe_ratio_std()
            df_out.append(df_tmp)
        return pd.concat(df_out, axis=1), pd.concat(df_rolling_alpha, axis=1), pd.concat(df_rolling_beta, axis=1), \
               pd.concat(df_rolling_sharpe, axis=1), pd.concat(df_rolling_rets, axis=1)

    def calculate_drawdown_2(
        self,
        input_indices: pd.Series
    ) -> pd.DataFrame:
        """Calculates drawdowns based on index level
            The turbo smart version. Based on brainpower level 9000
                Args:
                    input_indices (series):  has to be a panda series object.
                Returns:
                    pandas.core.frame.DataFrame: returns a dataframe with drawdowns
        """

        dd = pd.DataFrame(input_indices.div(input_indices.cummax()).sub(1))
        dd.columns = ["drawdowns_{}".format(input_indices.name)]

        return dd, dd.min()

    def get_perf_1_metrics(
        self,
        version: str,
    ) -> list[str]:
        return ['Start','End', 'Terminal Ret.', 'Ann. Ret.', 'Ann. Vol', 'Semi Dev.',
        'Skew', 'Kurt', 'Max DD', 'UCI', 'EDaR_B',  'Active Ret.', 'TE', 
        'SR', 'IR', 'Sortino', 'Calmar', 'UPI']

    def get_perf_2_metrics_prof(
        self,
    ) -> list[str]:
        return ['beta', 'alpha', 'max_ret', 'min_ret',
        'win_ratio']


    def get_perf_1_metrics_ama(
        self,
    ) -> list[str]:
        return ['Start','End', 'Terminal Ret.', 'Ann. Ret.', 'Ann. Vol', 
        'Max DD']

    def get_perf_2_metrics_ama(
        self,
    ) -> list[str]:
        return ['max_ret', 'min_ret', 'win_ratio']

    def get_performance_stats(
        self,
        version: str = 'prof',
    ) -> pd.DataFrame:
        df_perf1 = self.get_expost_retperf()
        if self.base_curr == CurrencyType.USD:
            dfs_perf = [self.df_rets[['Argan Net USD']], self.df_rets[['SPY_USD']], self.df_rets[['MSCIW_USD']]]
        elif self.base_curr == CurrencyType.EUR:
            dfs_perf = [self.df_rets[['Argan Net EUR']], self.df_rets[['MSCIW_EUR']]]
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")
        df_perf2 = self.get_vbt_performance(
            dfs=dfs_perf, 
            window=252, 
            df_bench=self.df_rets_bench, 
            freq=self.freq)
        ipdb.set_trace()
        df_perf1.loc[self.get_perf_1_metrics_prof(version), :]
        return df_perf1, df_perf2

    def tmp_open_eur_m(
        self,
        open_str: str = '15_175_025_0.15_0.4_0.01_075usd01gld06tlt0jpy015chf015_vol_scaleFalseT_EUR_full--USE'
    ) -> pd.DataFrame:
        df = pd.read_excel(
            f'./{open_str}.xlsx',
            sheet_name='cum_rets')
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        df.index.name = 'date'
        df = df.iloc[:,[0, 1]]
        df_old = df.add(1).pct_change()
        df_old.iloc[0, 1] =  -0.06
        live_rets = AllReturns(
            base_curr = CurrencyType.EUR,
            freq = FreqType.M,
            save_str0 = '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n',
            combi = [(0.1, 0.6, 0.0, 0.15, 0.15)],
            correct_index_fees = True,
            correct_ac_fx = False,
            perf_fees = 0.075,
            man_fees = 0.0125,
            vol_scale_df_safe=False).get_live_rets()
        df_old.loc['2024-05-21':] =  np.NaN
        df_out = pd.concat([df_old['Argan Fund Net'], live_rets], axis=1)
        df_out = df_out.loc[:, 'Argan Net EUR'].fillna(df_out.loc[:, 'Argan Fund Net']).to_frame()
        return df_out

    def tmp_open_eur_b(
        self,
    ) -> pd.DataFrame:
        return AllReturns(
            base_curr = CurrencyType.EUR,
            freq = FreqType.B,
            save_str0 = '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n',
            combi = [(0.1, 0.6, 0.0, 0.15, 0.15)],
            correct_index_fees = True,
            correct_ac_fx = False,
            perf_fees = 0.075,
            man_fees = 0.0125,
            vol_scale_df_safe=False).get_live_rets()


    def alpha_est_tmp(
        self,
        ret_vermogensbeheerder: float,
        period_vermogensbeheerder: list,
    ) -> float:
        df_bench = AllReturns(
            base_curr = CurrencyType.EUR,
            freq = FreqType.M,
            save_str0 = '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n',
            combi = [(0.1, 0.6, 0.0, 0.15, 0.15)],
            correct_index_fees = True,
            correct_ac_fx = False,
            perf_fees = 0.075,
            man_fees = 0.0125,
            vol_scale_df_safe=False)
        df_bench = df_bench.get_bench_rets_fin()
        df_bench = df_bench.loc[period_vermogensbeheerder[0]:period_vermogensbeheerder[1], ['MSCIW_EUR']]
        alpha_est = (df_bench.add(1).cumprod()**(12/df_bench.shape[0])-1).tail(1).values[0][0]
        alpha_est = ret_vermogensbeheerder - alpha_est
        return alpha_est


    def wealthman_adj(
            self,
            df_data: pd.DataFrame,
            div: int,
            wealthman_cols: tuple[str, str],
            ret_vermogensbeheerder: float,
            period_vermogensbeheerder: list,
    ) -> pd.DataFrame:
        df_out = df_data.copy(deep=True)
        df_out[wealthman_cols[0]] = df_out[wealthman_cols[1]]
        alpha_est = self.alpha_est_tmp(ret_vermogensbeheerder, period_vermogensbeheerder)
        df_out[wealthman_cols[0]] = df_out[wealthman_cols[0]].add(alpha_est/div)
        return df_out

    def tmp_open_all_eur_m(
            self,
            open_str: str = '15_175_025_0.15_0.4_0.01_075usd01gld06tlt0jpy015chf015_vol_scaleFalseT_EUR_full--USE',
            ret_vermogensbeheerder: float = 0.06,
            period_vermogensbeheerder: list = None,
            columns: list = None,
            wealthman_cols: tuple[str, str] = ('Vermogens beheerders', 'Aandelenmarkt (wereld)')
    ) -> pd.DataFrame:
        if period_vermogensbeheerder is None:
            period_vermogensbeheerder = ['2015', '2024']
        if columns is None:
            columns = ['Argan na alle kosten', 'Aandelenmarkt (wereld)', 'S&P 500']
        df_eur = self.tmp_open_eur_m(open_str)
        df_bench = AllReturns(
            base_curr = CurrencyType.EUR,
            freq = FreqType.M,
            save_str0 = '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n',
            combi = [(0.1, 0.6, 0.0, 0.15, 0.15)],
            correct_index_fees = True,
            correct_ac_fx = False,
            perf_fees = 0.075,
            man_fees = 0.0125,
            vol_scale_df_safe=False)
        df_bench = df_bench.get_bench_rets_fin()
        df_out = df_eur.join(df_bench).dropna().drop(columns=['BRKB_EUR'])
        df_out.columns = columns
        df_out = self.wealthman_adj(df_out, 12, wealthman_cols, ret_vermogensbeheerder, period_vermogensbeheerder)
        return df_out

    def tmp_open_all_eur_b(
        self,
        ret_vermogensbeheerder: float = 0.08,
        period_vermogensbeheerder: list = None,
        columns: list = None,
        wealthman_cols: tuple[str, str] = ('Vermogens beheerders', 'Aandelenmarkt (wereld)')
    ) -> pd.DataFrame:
        if period_vermogensbeheerder is None:
            period_vermogensbeheerder = ['2015', '2024']
        if columns is None:
            columns = ['Argan na alle kosten', 'Aandelenmarkt (wereld)', 'S&P 500']
        df_eur = self.tmp_open_eur_b()
        df_bench = AllReturns(
            base_curr = CurrencyType.EUR,
            freq = FreqType.B,
            save_str0 = '15_175_025_0.15_0.4_0.01_0.5_0.8_0.01_010150850307010101010101_fullavg_sigadj_NDX_vol_0_Falsendx_avgthbest_search_adj_autothTrue_autothtsTrue_threhn8_-0065__-0025_-0025_-1_0__n',
            combi = [(0.1, 0.6, 0.0, 0.15, 0.15)],
            correct_index_fees = True,
            correct_ac_fx = False,
            perf_fees = 0.075,
            man_fees = 0.0125,
            vol_scale_df_safe=False)
        df_bench = df_bench.get_bench_rets_fin()
        df_out = df_eur.join(df_bench).dropna().drop(columns=['BRKB_EUR'])
        df_out.columns = columns
        df_out = self.wealthman_adj(df_out, 252, wealthman_cols, ret_vermogensbeheerder, period_vermogensbeheerder)
        return df_out


 






        #hier benchmarks aanpassen met negatieve alpha om te laten zien wat we doen
        #dan laten plotten die clouds verwacht met gerealiseerd
        #voor morespace histogram
        #hetzelfde doen met Daily
        # return df_out





    # def get_usd_gld_rets(
    #     self,
    # ) -> pd.DataFrame:
    #     assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
    #     ipdb.set_trace()
    #     fc_perc = self.combi[0]
    #     gld_perc = self.combi[1]
    #     tlt_perc = self.combi[2]
    #     jpy_perc = self.combi[3]
    #     chf_perc = self.combi[4]
    #     df_rets = df_rets.copy(deep=True)
    #     alloc_sum = allocations.sum(axis=1).to_frame()
    #     alloc_sum.columns = ['alloc_sum']
    #     df_rets = df_rets.join(alloc_sum, how='outer').join(df_safe, how='outer')
    #     df_rets = df_rets[df_rets.dropna().index[0]:df_rets.dropna().index[-1]]
    #     assert df_rets.dropna().shape[0]  == df_rets.shape[0]
    #     if base_curr == 'EUR':
    #         fc_col = 'usdeur'
    #         df_rets_lc = df_rets.copy(deep=True)
    #         df_rets_lc[fc_col + '_arg'] = df_rets_lc[fc_col].mul(df_rets_lc['alloc_sum'])
    #         df_rets_lc = df_rets_lc.apply(lambda x: x.add(1).mul(df_rets_lc[fc_col + '_arg']
    #                                                             .add(1)).sub(1) if x.name == 'group' else x, axis=0)
    #     else:
    #         fc_col = 'eurusd'
    #         df_rets_lc = df_rets
    #     df_rets_lc.index.name = 'date'

    #     if (1-min_alloc_base > 0):
    #         df_rets_lc.loc[df_rets_lc['alloc_sum'] < 1-min_alloc_base-0.0005, 'alloc_rest'] = 1 - min_alloc_base - df_rets_lc.loc[
    #             df_rets_lc['alloc_sum'] < 1-min_alloc_base-0.0005, 'alloc_sum']
    #         df_rets_lc.loc[df_rets_lc['alloc_sum'] >= 1-min_alloc_base-0.0005, 'alloc_rest'] = 0
    #         df_rets_lc.loc[:, f'alloc_{fc_col}'] = df_rets_lc.loc[:, 'alloc_rest'] * fc_perc
    #         df_rets_lc.loc[:, 'alloc_gld'] = df_rets_lc.loc[:, 'alloc_rest'] * gld_perc
    #         df_rets_lc.loc[:, 'alloc_tlt'] = df_rets_lc.loc[:, 'alloc_rest'] * tlt_perc
    #         df_rets_lc.loc[:, 'alloc_jpy'] = df_rets_lc.loc[:, 'alloc_rest'] * jpy_perc
    #         df_rets_lc.loc[:, 'alloc_chf'] = df_rets_lc.loc[:, 'alloc_rest'] - df_rets_lc.loc[:, 'alloc_gld'] \
    #                                             - df_rets_lc.loc[:, f'alloc_{fc_col}'] - df_rets_lc.loc[:, 'alloc_tlt'] \
    #                                             - df_rets_lc.loc[:, 'alloc_jpy']
    #         assert (df_rets_lc.loc[:, [f'alloc_{fc_col}', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) >= \
    #                 df_rets_lc.loc[:, 'alloc_rest']-0.00001).all() & \
    #                 (df_rets_lc.loc[:, [f'alloc_{fc_col}', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) <= \
    #                 df_rets_lc.loc[:, 'alloc_rest'] + 0.00001).all()
    #         df_rets_lc[f'{fc_col}'] = df_rets_lc[f'{fc_col}'] * df_rets_lc.loc[:, f'alloc_{fc_col}']
    #         df_rets_lc['gld'] = df_rets_lc['gld'] * df_rets_lc.loc[:, 'alloc_gld']
    #         df_rets_lc['tlt'] = df_rets_lc['tlt'] * df_rets_lc.loc[:, 'alloc_tlt']
    #         df_rets_lc['jpy'] = df_rets_lc['jpy'] * df_rets_lc.loc[:, 'alloc_jpy']
    #         df_rets_lc['chf'] = df_rets_lc['chf'] * df_rets_lc.loc[:, 'alloc_chf']
    #         df_rets_lc['group'] = df_rets_lc['group'] + df_rets_lc[f'{fc_col}'] + \
    #                                 df_rets_lc['gld'] +  df_rets_lc['tlt'] + df_rets_lc['jpy'] + df_rets_lc['chf']
    #     return df_rets_lc[['group']]








def get_div(combs, df_safe, pkls, base_curr):
    ipdb.set_trace()
    allocations = get_allocations(pkls)
    assert base_curr in ['EUR', 'USD'], "base_curr must be EUR or USD"
    df_out = []
    allocations_sum = allocations.sum(axis=1).to_frame()
    allocations_sum.columns = ['alloc']
    df_safe = df_safe.join(allocations_sum, how='outer')[df_safe.join(allocations_sum, how='outer').dropna().index[0]:
                                    df_safe.join(allocations_sum, how='outer').dropna().index[-1]]
    if base_curr == 'EUR':
        df_safe['for_curr'] = df_safe['usdeur']
    else:
        df_safe['for_curr'] = df_safe['eurusd']    
    for weight in combs:
        min_alloc_base = weight[0]
        w1 = weight[1:]
        if (sum(w1) >= 0.999)  & (sum(w1) <= 1.001):
            fc_perc = w1[0]
            gld_perc = w1[1]
            tlt_perc = w1[2]
            jpy_perc = w1[3]
            df_test = df_safe.copy(deep=True)
            if (1 - min_alloc_base > 0):
                df_test.loc[df_test['alloc'] < 1 - min_alloc_base - 0.0005, 'alloc_rest'] = 1 - min_alloc_base - \
                            df_test.loc[df_test['alloc'] < 1 - min_alloc_base - 0.0005, 'alloc']
                df_test.loc[df_test['alloc'] >= 1 - min_alloc_base - 0.0005, 'alloc_rest'] = 0
                df_test.loc[:, 'alloc_fc'] = df_test.loc[:, 'alloc_rest'] * fc_perc
                df_test.loc[:, 'alloc_gld'] = df_test.loc[:, 'alloc_rest'] * gld_perc
                df_test.loc[:, 'alloc_tlt'] = df_test.loc[:, 'alloc_rest'] * tlt_perc
                df_test.loc[:, 'alloc_jpy'] = df_test.loc[:, 'alloc_rest'] * jpy_perc
                df_test.loc[:, 'alloc_chf'] = df_test.loc[:, 'alloc_rest'] - df_test.loc[:, 'alloc_gld'] \
                                                  - df_test.loc[:, 'alloc_fc'] - df_test.loc[:, 'alloc_tlt'] \
                                                    - df_test.loc[:, 'alloc_jpy']
                assert (df_test.loc[:, ['alloc_fc', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) >= \
                        df_test.loc[:, 'alloc_rest'] - 0.00001).all() & \
                       (df_test.loc[:, ['alloc_fc', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) <= \
                        df_test.loc[:, 'alloc_rest'] + 0.00001).all()
                df_test['for_curr'] = df_test['for_curr'] * df_test.loc[:, 'alloc_fc']
                df_test['gld'] = df_test['gld'] * df_test.loc[:, 'alloc_gld']
                df_test['tlt'] = df_test['tlt'] * df_test.loc[:, 'alloc_tlt']
                df_test['jpy'] = df_test['jpy'] * df_test.loc[:, 'alloc_jpy']
                df_test['chf'] = df_test['chf'] * df_test.loc[:, 'alloc_chf']
                df_test['out'] = df_test['for_curr'] + \
                                       df_test['gld'] + df_test['tlt'] + df_test['jpy'] + df_test['chf']
                out = pd.DataFrame([df_test['out'].vbt.returns(freq='B', defaults=dict(risk_free=0)).sharpe_ratio(),
                                   min_alloc_base, w1]).T
                out.columns = ['sh', 'min_alloc', 'mix']
                df_out.append(out)

    return pd.concat(df_out).sort_values(by='sh', ascending=False)

def open_pkl(save_str0: str):
    with open(
            (
                    f"{save_str0}.pkl"),
                    'rb') as f:
        pfs = pkl.load(f)
    with open(
            (
            f"./{save_str0}_2019.pkl"),
            'rb') as f:
        pfs2 = pkl.load(f)
    return pfs, pfs2


def get_alloc_options():
    min_alloc_options = [0, 0.1, 0.25, 0.5]
    fc_alloc_options = [0, 1/6, 2/6, 3/6]
    gld_alloc_options = [0, 1/6, 2/6, 3/6, 4/6, 5/6]
    tlt_alloc_options = [0, 1/6, 2/6, 3/6, 4/6, 5/6]
    jpy_alloc_options = [0, 1/6, 2/6, 3/6, 4/6, 5/6]
    chf_alloc_options = [0, 1/6, 2/6, 3/6, 4/6, 5/6]
    return list(product(min_alloc_options, fc_alloc_options, gld_alloc_options,
                       tlt_alloc_options, jpy_alloc_options, chf_alloc_options))

def get_allocations(pfs: list[vbt.portfolio.base.Portfolio]):
    allocation_list = []
    for pf in pfs:
        allocations = pd.concat([i.allocations for i in pf])
        allocations.index = allocations.index.tz_localize(None)
        allocation_list.append(allocations)
    return pd.concat([allocation_list[0]['2005':'2021'], allocation_list[1]['2022':]])


def get_usd_gld_rets(
        df_rets: pd.DataFrame, 
        allocations: pd.DataFrame, 
        min_alloc_base: float,
        combi: tuple[float, float, float, float], 
        base_curr: str,
        df_safe: pd.DataFrame
    ) -> pd.DataFrame:
    assert base_curr in ['EUR', 'USD']
    ipdb.set_trace()
    fc_perc = combi[0]
    gld_perc = combi[1]
    tlt_perc = combi[2]
    jpy_perc = combi[3]
    chf_perc = combi[4]
    df_rets = df_rets.copy(deep=True)
    alloc_sum = allocations.sum(axis=1).to_frame()
    alloc_sum.columns = ['alloc_sum']
    df_rets = df_rets.join(alloc_sum, how='outer').join(df_safe, how='outer')
    df_rets = df_rets[df_rets.dropna().index[0]:df_rets.dropna().index[-1]]
    assert df_rets.dropna().shape[0]  == df_rets.shape[0]
    if base_curr == 'EUR':
        fc_col = 'usdeur'
        df_rets_lc = df_rets.copy(deep=True)
        df_rets_lc[fc_col + '_arg'] = df_rets_lc[fc_col].mul(df_rets_lc['alloc_sum'])
        df_rets_lc = df_rets_lc.apply(lambda x: x.add(1).mul(df_rets_lc[fc_col + '_arg']
                                                             .add(1)).sub(1) if x.name == 'group' else x, axis=0)
    else:
        fc_col = 'eurusd'
        df_rets_lc = df_rets
    df_rets_lc.index.name = 'date'

    if (1-min_alloc_base > 0):
        df_rets_lc.loc[df_rets_lc['alloc_sum'] < 1-min_alloc_base-0.0005, 'alloc_rest'] = 1 - min_alloc_base - df_rets_lc.loc[
            df_rets_lc['alloc_sum'] < 1-min_alloc_base-0.0005, 'alloc_sum']
        df_rets_lc.loc[df_rets_lc['alloc_sum'] >= 1-min_alloc_base-0.0005, 'alloc_rest'] = 0
        df_rets_lc.loc[:, f'alloc_{fc_col}'] = df_rets_lc.loc[:, 'alloc_rest'] * fc_perc
        df_rets_lc.loc[:, 'alloc_gld'] = df_rets_lc.loc[:, 'alloc_rest'] * gld_perc
        df_rets_lc.loc[:, 'alloc_tlt'] = df_rets_lc.loc[:, 'alloc_rest'] * tlt_perc
        df_rets_lc.loc[:, 'alloc_jpy'] = df_rets_lc.loc[:, 'alloc_rest'] * jpy_perc
        df_rets_lc.loc[:, 'alloc_chf'] = df_rets_lc.loc[:, 'alloc_rest'] - df_rets_lc.loc[:, 'alloc_gld'] \
                                            - df_rets_lc.loc[:, f'alloc_{fc_col}'] - df_rets_lc.loc[:, 'alloc_tlt'] \
                                            - df_rets_lc.loc[:, 'alloc_jpy']
        assert (df_rets_lc.loc[:, [f'alloc_{fc_col}', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) >= \
                df_rets_lc.loc[:, 'alloc_rest']-0.00001).all() & \
                (df_rets_lc.loc[:, [f'alloc_{fc_col}', 'alloc_gld', 'alloc_tlt', 'alloc_jpy', 'alloc_chf']].sum(axis=1) <= \
                df_rets_lc.loc[:, 'alloc_rest'] + 0.00001).all()
        df_rets_lc[f'{fc_col}'] = df_rets_lc[f'{fc_col}'] * df_rets_lc.loc[:, f'alloc_{fc_col}']
        df_rets_lc['gld'] = df_rets_lc['gld'] * df_rets_lc.loc[:, 'alloc_gld']
        df_rets_lc['tlt'] = df_rets_lc['tlt'] * df_rets_lc.loc[:, 'alloc_tlt']
        df_rets_lc['jpy'] = df_rets_lc['jpy'] * df_rets_lc.loc[:, 'alloc_jpy']
        df_rets_lc['chf'] = df_rets_lc['chf'] * df_rets_lc.loc[:, 'alloc_chf']
        df_rets_lc['group'] = df_rets_lc['group'] + df_rets_lc[f'{fc_col}'] + \
                                df_rets_lc['gld'] +  df_rets_lc['tlt'] + df_rets_lc['jpy'] + df_rets_lc['chf']
    return df_rets_lc[['group']]

def get_pf_rets(pfs: list[vbt.portfolio.base.Portfolio]):
    ret_list = []
    for pf in pfs:
        df_rets = pd.concat([i.returns for i in pf])
        df_rets.index = df_rets.index.tz_localize(None)
        ret_list.append(df_rets.iloc[1:].to_frame())
    return pd.concat([ret_list[0]['2005':'2021'], ret_list[1]['2022':]])

def get_rets(
        perf_fees: float, 
        man_fees: float, 
        pfs: list[vbt.portfolio.base.Portfolio], 
        min_alloc_base: float,
        combi: tuple[float, float, float, float], 
        base_curr: str,
        df_safe: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    allocations = get_allocations(pfs)
    df_rets = get_pf_rets(pfs)
    df_rets_out = df_rets.copy(deep=True)
    df_rets_out = get_usd_gld_rets(df_rets_out, allocations, min_alloc_base, combi, base_curr, df_safe)

    df_rets_out_net = df_rets_out.sub(man_fees / 252).mul((1 - perf_fees))
    df_rets_out_net.columns = ['net_pnl']
    return allocations, df_rets_out, df_rets_out_net


def prep_live_rets(
        man_fees: float,
        perf_fees: float,
        live_rets_eur: List[float], 
        live_rets_usd: List[float], 
        base_curr: str
    ) -> pd.DataFrame:
    assert base_curr in ['EUR', 'USD']
    if base_curr == 'EUR':
        live_rets_lc = live_rets_eur
    else:
        live_rets_lc = live_rets_usd
    df_new = pd.DataFrame(index = pd.date_range(start='2024-05-01', periods=len(live_rets_lc), freq='M'),
                          columns = ['Argan Fund'])
    df_new['Argan Fund'] = live_rets_lc
    df_new.index.name = 'date'
    df_new['Argan Fund Net'] = df_new['Argan Fund'].sub(man_fees*100 / 12)#.mul((1 - perf_fees))
    df_new = df_new.div(100)
    return df_new


def produce_annret_table(rets, col_name):
    rets = rets.copy()
    rets['Month'] = rets.index.to_period('M').strftime('%m')  # .month_name(locale = 'English')
    rets['year'] = rets.index.to_period('M').strftime('%Y')
    rets.index.name = 'date'
    month_cols = ['January', 'February', 'March',
                    'April', 'May', 'June', 'July', 'August', 'September', 'October',
                    'November', 'December', 'Annual Return']
    rets_pivot = rets.reset_index().pivot(index='year', columns='Month', values=col_name).mul(100).round(2)
    rets_pivot['Annual Return'] = list(
        rets.groupby('year')[col_name].apply(lambda x: x.add(1).cumprod().sub(1).tail(1)).mul(100).values.round(2))
    rets_pivot.columns = month_cols
    return rets_pivot

def get_trade_records(
        pfs: List[vbt.Portfolio],
) -> pd.DataFrame:
    df_out = []

    for pf in tqdm(pfs, desc='getting trade records', total=len(pfs)):
        df_close = pf.orders.close
        df_close.index = df_close.index.tz_localize(None)
        date = df_close.index[0]
        df_orders = pf.orders.records_readable
        nav = pf.value
        df_orders.index = [date] * df_orders.shape[0]
        df_orders['nav'] = nav.values[0]
        df_out.append(df_orders)
    return pd.concat(df_out)


def get_turnover_stats(pfs: List[vbt.Portfolio]):

    trade_records = get_trade_records(pfs[0]+pfs[1])
    annual_turnover = []
    for date, ann_trades in trade_records.loc['2005':'2024'].groupby(pd.Grouper(freq='A')):
        avg_assets = ann_trades['nav'].mean() #(ann_trades.iloc[-1]['nav'] + ann_trades.iloc[0]['nav'])/2
        df_sell = ann_trades.loc[ann_trades['Side']=='Sell', ['Size', 'Price']]
        purchases = (df_sell['Size'] * df_sell['Price']).sum()
        df_buy = ann_trades.loc[ann_trades['Side'] == 'Buy', ['Size', 'Price']]
        sales = (df_buy['Size'] * df_buy['Price']).sum()
        annual_turnover.append(pd.DataFrame([max(purchases, sales) / avg_assets], index=[date], columns=['Turnover']))
    return pd.concat(annual_turnover)

def get_allocation_dyn(allocations: pd.DataFrame, lev_mul: float):
    allocations_vis = allocations.copy()
    allocations_vis['lev_etf'] = allocations_vis['lev_etf'].mul(lev_mul)
    allocations_vis.index = allocations_vis.index.tz_localize(None)
    allocations_vis['tot'] = allocations_vis.sum(axis=1).to_frame().mul(100)
    return allocations_vis

def get_allocation_stats(allocations: pd.DataFrame, lev_mul: float):
    out = []
    for col in allocations.drop('lev_etf', axis=1).columns:
        print(col)
        tmp = allocations[[col]]!=0
        tmp.index = tmp.index.tz_localize(None)
        tmp = tmp[col].groupby((~tmp[col]).cumsum()).cumsum().to_frame()
        tmp = tmp[(tmp.shift(-1) == 0) & (tmp.shift(1) != 0)].dropna()
        tmp.columns = ['holding_times']
        out.append(tmp)
    df_holdings = pd.concat(out)
    allocations_vis = allocations.copy()
    allocations_vis['lev_etf'] = allocations_vis['lev_etf'].mul(lev_mul)
    allocations_vis.index = allocations_vis.index.tz_localize(None)
    df_exposure = allocations_vis.sum(axis=1).to_frame().mul(100).round(2)
    df_exposure.columns = ['Exposure']
    # heatmaps met means waar de mean ligt, is er een andere manier om het mooi te visualiseren .
    allocations_vis2 = allocations.copy()
    df_cash = allocations_vis2.sum(axis=1).sub(1).mul(-100).to_frame().round(2)
    df_cash.index = df_cash.index.tz_localize(None)
    df_cash.columns = ['Cash']

    df_max_exposure = allocations.drop(['lev_etf', 'tsy', 'SPHQ Equity'], axis=1).max(axis=1).to_frame().mul(100).round(2)
    df_max_exposure.index = df_max_exposure.index.tz_localize(None)
    df_max_exposure.columns = ['Max Single Stock Exposure']

    df_top_5 = allocations.drop(['lev_etf', 'tsy', 'SPHQ Equity'], axis=1)[
        allocations.drop(['lev_etf', 'tsy', 'SPHQ Equity'], axis=1)\
    .rank(axis=1, ascending=False, method='first').le(5)].fillna(0)
    df_top_5 = (df_top_5.sum(axis=1)/allocations.drop(['lev_etf', 'tsy', 'SPHQ Equity'], axis=1).sum(axis=1)).to_frame().mul(100).round(2)
    df_top_5.index = df_top_5.index.tz_localize(None)
    df_top_5.columns = ['Top 5 Stocks % of NAV']
    rolling_exposure = df_exposure.rolling(window=12*21*5).mean()
    rolling_exposure.columns = ['Rolling Exposure']
    print(df_cash.join(df_exposure).join(df_max_exposure).join(df_top_5).describe()
        .join(df_holdings[df_holdings!=0].dropna().describe()).join(rolling_exposure.dropna().describe()).to_string())
    return df_cash.join(df_exposure).join(df_max_exposure).join(df_top_5).describe()\
        .join(df_holdings[df_holdings!=0].dropna().describe()).join(rolling_exposure.dropna().describe())


def get_correlation_stats(
    dfs: List[pd.DataFrame], 
    bench_col: Union[int, str],
    window: int = 12 * 5
    ) -> pd.DataFrame:
    df_out = pd.concat(dfs, axis=1)
    for col in df_out.columns:
        df_out[col] = df_out[col].rolling(window).apply(lambda x: x.to_frame().corrwith(df_out[bench_col]))
    return df_out


        

# def prep_rets(df_all_m: pd.DataFrame, freq: FreqType):
#     df_m1wo_rets = pov.get_m1wo_rets(base_curr)
#         allocations, df_rets_out, df_rets_out_net = get_rets(perf_fees, man_fees, 
#                                                 pfs, min_alloc_base, combi, base_curr, df_safe)
#         df_all = df_m1wo_rets[df_rets_out.index[0]:df_rets_out.index[-1]].join(df_rets_out, how='outer').join(df_rets_out_net, how='outer')
#         df_all.index.name = 'date'
#         df_all.columns = ['MSCI World', 'SP500 ETF', 'Berkshire Hathaway Class B', 'usdeur', 'eurusd', 'Argan Fund', 'Argan Fund Net']
#         assert df_all.dropna().shape[0] == df_all.shape[0]
#         df_rf=pd.DataFrame(index=pd.date_range(start=df_all.index[0], periods=len(df_all), freq=freq.value))
#         df_rf[f'USD_rf_rets{freq.value}_'] = 0
#         df_all_m = df_all.groupby(pd.Grouper(freq='M')).apply(
#         lambda x: x.fillna(0).add(1).cumprod().tail(1).sub(1)
#         ).reset_index(level=[1]).drop('date', axis=1)
#         df_rf_m = pd.DataFrame(0, index = df_all_m.index, columns=[f'USD_rf_rets{freq.value}_'])
#         if include_live:
#             df_live = pov.prep_live_rets(man_fees, perf_fees, live_eur_rets, live_usd_rets, base_curr)
#             for col in df_live.columns:
#                 df_all_m.loc['2024-05-31':, col]  = df_live.loc['2024-05-31':, col]
#         df_all_m = df_all_m[['Argan Fund', 'Argan Fund Net', 
#                              'Berkshire Hathaway Class B', 'SP500 ETF', 'MSCI World']]

def get_port_obj():
    signals = sig.VolScaledSigs('all_sigs', levels=[{"neutral": 1.25, "ow": 1.75, "uw": 0.25}],
                                vol_lb=10, vol_budget=None, full_bt=True,
                                average_thresh='custom',
                                average_thresh_levels_in=[[0.15], [0.078]],
                                bt_version='23_nonorm',
                                ht=None, lt=None)  # , bt_version='23_nonorm')
    signals = signals.get_vol_scaled({"neutral": 0.25, "ow": 0.5, "uw": 0.25}, {},
                                     'max_uw')
    df_holdings = holdings.QUALHoldingsRets()
    bt_prices = df_holdings.old_rets[:'2024-02-29']
    bt_holdings = df_holdings.clean_holdings[0]
    df_cash = pd.DataFrame(index=bt_prices.index, columns=['cash'])
    df_cash.iloc[0] = 1000
    df_cash = df_cash.fillna(0)
    df_sigs_up = signals[0][['pos_lev']]
    df_sigs_up.columns = ['TARGET_LEVERAGE']
    df_sigs_down = signals[0][['pos_qual']]
    df_sigs_down.columns = ['TARGET_LEVERAGE']
    df_lev = pd.read_excel('C:/Users/alire/Dropbox/db_backups/bbg_data/tqq_data.xlsx')[['date', 'TQQQ US EquityB_']]
    df_lev['date'] = pd.to_datetime(df_lev['date'])
    df_lev = df_lev.set_index('date')
    portfolio = port_sim.PortfolioSim(bt_prices, bt_holdings, df_cash,
                                      equal_weight=False, max_weight=None, top_stocks=20,
                                      rebalance_method='hybrid_overlay',
                                      rebal_thresh_overlay=[0.025, 0.025, 0.1],
                                      df_overlay=df_sigs_down,
                                      df_etf_leverage=(df_lev, df_sigs_up, 3),
                                      max_vol_hld=None, tx_costs=0.0002, slippage=0.0002,
                                      starting_cash=10000000, half_lev_uw=True)
    return portfolio

def get_fin_performance(
        end_date: str,
        bench_col: str,
        min_alloc_lc: float,
        combi: tuple[float, float, float, float],
        base_curr: str,
        include_live: bool,
        save_str0: str,
        pfs: List[vbt.Portfolio],
        vol_scale_df_safe: bool,
        lev_mul: float,
        freq: FreqType,
    ) -> None:
    ipdb.set_trace()
    allocations, df_all_m, df_rf_m = prep_rets(df_all_m, freq)
    portfolio = pov.get_port_obj()
    usd_perc = combi[0]
    gld_perc = combi[1]
    tlt_perc = combi[2]
    jpy_perc = combi[3]
    chf_perc = combi[4]
    turnover_stats = get_turnover_stats(pfs)
    allocation_stats = get_allocation_stats(allocations, lev_mul)
    allocation_dyn = get_allocation_dyn(allocations, lev_mul)
    assert base_curr in ['EUR', 'USD']
    df_perf_a = []
    for df in [df_all_m[['Argan Fund', 'Argan Fund Net', 'Berkshire Hathaway Class B', bench_col]],
               df_all_m[['Argan Fund', 'Argan Fund Net', 'Berkshire Hathaway Class B', bench_col]][:'2012'],
               df_all_m[['Argan Fund', 'Argan Fund Net', 'Berkshire Hathaway Class B', bench_col]]['2013':end_date]]:
        df_perf_a.append(portfolio.get_performance(df,
                                                   df_bench=df_all_m[[bench_col]].rename(columns={bench_col: 'bench'}),
                                                   df_rf_rets=df_rf_m, freq=FreqType.M))
    df_perf_b = []
    df_alphas = []
    df_betas = []
    df_sharpes = []
    df_retss = []
    df_corrs = []
    df_cum_rets = []
    for dfs in [[df_all_m[['Argan Fund']],
                 df_all_m[['Argan Fund Net']],
                 df_all_m[['Berkshire Hathaway Class B']],
                 df_all_m[[bench_col]]],
                [df_all_m[['Argan Fund']][:'2012'],
                 df_all_m[['Argan Fund Net']][:'2012'],
                 df_all_m[['Berkshire Hathaway Class B']][:'2012'],
                 df_all_m[[bench_col]][:'2012']],
                [df_all_m[['Argan Fund']]['2013':end_date],
                 df_all_m[['Argan Fund Net']]['2013':end_date],
                 df_all_m[['Berkshire Hathaway Class B']]['2013':end_date],
                 df_all_m[[bench_col]]['2013':end_date]]
                ]:
        df_perf, df_alpha, df_beta, df_sharpe, df_rets = \
            get_performance(dfs[:3],
                            window=12 * 5,
                            df_bench=dfs[3],
                            freq='M')
        df_perf_b.append(df_perf)
        df_alphas.append(df_alpha)
        df_betas.append(df_beta)
        df_sharpes.append(df_sharpe)
        df_retss.append(df_rets)
        df_corrs.append(get_correlation_stats(dfs, bench_col, window=12 * 5))
        df_cum_rets.append(pd.concat(dfs, axis=1).add(1).cumprod().sub(1))

    perc_string = str(1-min_alloc_lc).replace('.', '') + 'usd' + str(round(usd_perc, 2)).replace('.', '') \
                  + 'gld' +  str(round(gld_perc, 2)).replace('.', '') \
                  + 'tlt' + str(round(tlt_perc, 2)).replace('.', '') \
                  + 'jpy' + str(round(jpy_perc, 2)).replace('.', '') \
                  + 'chf' + str(round(chf_perc, 2)).replace('.', '') \
                  + '_vol_scale' + str(vol_scale_df_safe) + '_new'

    save_str = f'{save_str0[:25]}{perc_string}{str(include_live)[0]}_{base_curr}_full'
    with pd.ExcelWriter(f'{save_str}.xlsx') as writer:
        pd.concat(df_perf_a, axis=1).to_excel(writer, sheet_name='perf_a')
        pd.concat(df_perf_b, axis=1).to_excel(writer, sheet_name='perf_b')
        pd.concat(df_alphas, axis=1).to_excel(writer, sheet_name='alphas')
        pd.concat(df_betas, axis=1).to_excel(writer, sheet_name='betas')
        pd.concat(df_sharpes, axis=1).to_excel(writer, sheet_name='sharpes')
        pd.concat(df_retss, axis=1).to_excel(writer, sheet_name='retss'),
        pd.concat(df_corrs, axis=1).to_excel(writer, sheet_name='corrs')
        pd.concat(df_cum_rets, axis=1).to_excel(writer, sheet_name='cum_rets')
        pd.concat([produce_annret_table(df_all_m[:end_date], 'Argan Fund Net'),
                           produce_annret_table(df_all_m[:end_date], 'MSCI World')], axis=1).to_excel(writer, sheet_name='annual_tables')
        turnover_stats.to_excel(writer, sheet_name='turnover_stats')
        allocation_stats.to_excel(writer, sheet_name='allocation_stats')
        allocation_dyn.to_excel(writer, sheet_name='allocation_dyn')
