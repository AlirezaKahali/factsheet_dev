from importlib import reload
from typing import List, Dict, Optional, Union
from itertools import product

import numpy as np
from datetime import datetime, timedelta
import dill as pkl
import pandas as pd
import warnings

from sympy.sets.handlers import intersection

warnings.filterwarnings('ignore')
from tqdm import tqdm
import pyfredapi as pf
from vectorbtpro import *
import ipdb
from src.skynet_rets.enums import (CurrencyType, FreqType,
                                 DerivedDataTypeLevel1, DerivedDataTypeLevel2, BBGExchToCurr)
from vectorbtpro import *
import matplotlib.pyplot as plt
from pandas.tseries.offsets import BDay
from src.skynet_rets.sig_eval_helpers import SignalEval
import os
from matplotlib.ticker import FuncFormatter
from pandas import ExcelWriter
import io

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
        self._df_bbg_equity = None
        self.bt = bt
    def get_bbg_equity_columns(self) -> list:
        return ['IWDA NA Equity', 'URTH US Equity', 'SPY US Equity',
                'BRK/B US Equity', 'SPHQ US Equity', 'GLD US Equity', 'TLT US Equity',
                'TQQQ US Equity', 'QQQ US Equity']

    # def get_bbg_index_columns(self) -> list:
    #     return ['M1WO Index', 'M1WONQ Index', 'M1WOQU Index',
    #             'MSDEWIN Index', 'SPXQUT Index', 'NQFFLQN Index',
    #             'XAUUSD Curncy', 'NNDX Index', 'NQ1 Index', 'SPBDUSLT Index',
    #             'CHFUSD Curncy', 'USDEUR Curncy', 'EURUSD Curncy', 'JPYUSD Curncy']
    def get_bbg_index_columns(self) -> list:
        return ['M1WO Index', 'M1WONQ Index', 'M1WOQU Index',
                'MSDEWIN Index', 'SPXQUT Index',
                'XAUUSD Curncy', 'M7EU Index',
                'M1US Index', 'SPBDUSLT Index', 'XNDX Index', 'NQ1 Index',
                'CHFUSD Curncy', 'USDEUR Curncy', 'EURUSD Curncy', 'JPYUSD Curncy',
                'CHFEUR Curncy', 'DKKUSD Curncy', 'DKKEUR Curncy', 'GBPUSD Curncy',
                'GBPEUR Curncy', 'SEKEUR Curncy', 'SEKUSD Curncy', 'SGDEUR Curncy',
                'SGDUSD Curncy']

    def get_bbg_equity_fix_dict(self) -> dict:
        return {'IWDA NA Equity': '2009-10', 'URTH US Equity': '2013-12',
                'SPY US Equity': '1993-01', 'BRK/B US Equity': '1996-05',
                'SPHQ US Equity': '2005-12', 'GLD US Equity': '2004-11',
               'TLT US Equity': '2002-07', 'TQQQ US Equity': '2010-03',
                'QQQ US Equity': '1999-04'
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
                'JPYUSD Curncy':{'M': '1970-12', 'B': '1970-12'},
                'M7EU Index':{'M': '1999-01', 'B': '1999-01'},
                'M1US Index':{'M': '1970-01', 'B': '2001-01'},
                'SPBDUSLT Index': {'M': '1990-01', 'B': '1990-01'},
                'XNDX Index': {'M': '1999-03', 'B': '1999-03'},
                'NQ1 Index': {'M': '1999-07', 'B': '1999-07'},
                'CHFEUR Curncy': {'M': '1999-01', 'B': '1999-01'},
                'DKKUSD Curncy': {'M': '1971-01', 'B': '1971-01'},
                'DKKEUR Curncy': {'M': '1999-01', 'B': '1999-01'},
                'GBPUSD Curncy': {'M': '1971-01', 'B': '1971-01'},
                'GBPEUR Curncy': {'M': '1999-01', 'B': '1999-01'},
                'SEKEUR Curncy': {'M': '1989-01', 'B': '1989-01'},
                'SEKUSD Curncy': {'M': '1971-01', 'B': '1971-01'},
                'SGDEUR Curncy': {'M': '1989-01', 'B': '1989-01'},
                'SGDUSD Curncy': {'M': '1990-02', 'B': '1990-02'}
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
                    'XAUUSD Curncy':0.004/div,
                    'M7EU Index':0.0024/div,
                    'M1US Index':0.0024/div,
                    'SPBDUSLT Index': 0.004/div,
                    'XNDX Index':0.0024/div
                    }
        else:
            return {'M1WO Index': 0,#0.0024/div,
                    'M1WONQ Index': 0,
                    'M1WOQU Index':0,
                    'MSDEWIN Index':0,#0.0024/div,
                    'SPXQUT Index':0,
                    'XAUUSD Curncy':0.004/div,
                    'M7EU Index':0.0024/div,
                    'M1US Index':0.0024/div,
                    'SPBDUSLT Index': 0.004 / div,
                    'XNDX Index': 0.0024 / div
                    }
    @property
    def df_bbg_index(self) -> pd.DataFrame:
        if self._df_bbg_index is None:
            self._df_bbg_index = self.get_saved_bbg_data(asset_type='index')[self.get_bbg_index_columns()]
        return self._df_bbg_index

    @property
    def df_bbg_equity(self) -> pd.DataFrame:
        if self._df_bbg_equity is None:
            self._df_bbg_equity = self.get_saved_bbg_data(asset_type='equity')[self.get_bbg_equity_columns()]
        return self._df_bbg_equity

    def get_saved_bbg_data(
            self,
            asset_type: str
    ) -> pd.DataFrame:
        if asset_type == 'index':
            field_use = 'PX_LAST'
            data_path = "./data/benches.csv"
        elif asset_type == 'equity':
            field_use = 'DAY_TO_DAY_TOT_RETURN_GROSS_DVDS'
            data_path = "./data/benches.csv"    
        elif asset_type == 'ticker':
            field_use = 'TOT_RETURN_INDEX_GROSS_DVDS'
            data_path = "./tickers/ticker_data.csv"
        else:
            raise Exception(f"asset_type {asset_type} not supported, must be 'index', 'equity' or 'ticker'")
        df_data = pd.read_csv(data_path)[['DATE', 'IDENTIFIER', field_use]]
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
            prices_only: bool = False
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
            if not prices_only:
                df_data.loc[fill_ix, key] = df_data.loc[fill_ix, key].pct_change()
        df_out = df_data
        if not prices_only:
            if self.correct_index_fees:
                for key in self.get_bbg_index_fee_dict():
                    df_out.loc[:, key] = df_out.loc[:, key].sub(self.get_bbg_index_fee_dict()[key])
        return df_out

    def get_saved_bbg_equity_rets(
            self
    ) -> pd.DataFrame:
        df_data = self.df_bbg_equity.copy().resample('B').last().div(100)
        df_data = df_data.loc[df_data.apply(lambda x: x.dropna().index[0]).min():]
        fix_dict = self.get_bbg_equity_fix_dict()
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
        elif asset_class == 'equity':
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

    def get_wallie_bench_cols(
            self
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        return ['M1US Index', 'M7EU Index', 'M1WO Index', 'M1WOQU Index']

    
    def get_wallie_bench_colnames(
            self
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        return [f'M1US_{self.base_curr.value}', f'M7EU_{self.base_curr.value}',
                f'MSCIW_{self.base_curr.value}', f'M1WOQU_{self.base_curr.value}']

    def get_finbench_colnames(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'equity':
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
        elif asset_class == 'equity':
            if self.bt:
                raise NotImplementedError
                # return [f'SPY_{self.base_curr.value}', f'SPHQ_{self.base_curr.value}',
                #  f'BRKB_{self.base_curr.value}']
            else:
                return [f'SPY_{self.base_curr.value}', f'BRKB_{self.base_curr.value}']
        else:
            raise NotImplementedError

    def get_fxconv_eur_wallie_cols(
            self,
            currency: CurrencyType
    ) -> list:
        assert currency in [CurrencyType.EUR, CurrencyType.USD]
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if currency == CurrencyType.EUR:
            return [f'M1US_{self.base_curr.value}', 
            f'MSCIW_{self.base_curr.value}', f'M1WOQU_{self.base_curr.value}']
        elif currency == CurrencyType.USD:
            return [f'M7EU_{self.base_curr.value}']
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

    def get_wallie_bench_rets(self) -> pd.DataFrame:
        df_index = self.get_saved_bbg_index_rets()[self.get_wallie_bench_cols()]
        df_index.columns = self.get_wallie_bench_colnames()
        if self.base_curr == CurrencyType.EUR:
            df_index = self.convert_fx(df_data=df_index,
            df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            cols=self.get_fxconv_eur_wallie_cols(currency=CurrencyType.EUR))
        elif self.base_curr == CurrencyType.USD:
            df_index = self.convert_fx(df_data=df_index,
            df_fx=self.get_saved_bbg_index_rets()[['EURUSD Curncy']],
            cols=self.get_fxconv_eur_wallie_cols(currency=CurrencyType.USD))
        else:
            raise NotImplementedError
        df_index[f'50US50EU_{self.base_curr.value}'] = df_index[[f'M1US_{self.base_curr.value}', f'M7EU_{self.base_curr.value}']].mean(axis=1)
        return df_index

    def get_bench_rets_fin(self) -> pd.DataFrame:
        df_equity = self.get_saved_bbg_equity_rets()[self.get_finbench_cols('equity')]
        df_equity.columns = self.get_finbench_colnames(asset_class='equity')
        df_index = self.get_saved_bbg_index_rets()[self.get_finbench_cols('index')]
        df_index.columns = self.get_finbench_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            if self.get_fxconv_cols('equity') is not None:
                df_equity = self.convert_fx(df_data=df_equity,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                         cols=self.get_fxconv_cols('equity'))
            if self.get_fxconv_cols('index') is not None:
                df_index = self.convert_fx(df_data=df_index,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                           cols=self.get_fxconv_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols():
            df_equity.loc[:, pair[0]] = df_equity.loc[:, pair[0]].fillna(df_index.loc[:, pair[1]])
        return df_equity



    def get_bench_rets_bt(self) -> pd.DataFrame:
        import ipdb
        ipdb.set_trace()
        df_equity = self.get_saved_bbg_equity_rets()[self.get_finbench_cols('equity')]
        df_equity.columns = self.get_finbench_colnames(asset_class='equity')
        df_index = self.get_saved_bbg_index_rets()[self.get_finbench_cols('index')]
        df_index.columns = self.get_finbench_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            raise NotImplementedError
            # if self.get_fxconv_cols('equity') is not None:
            #     df_equity = self.convert_fx(df_data=df_equity,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                              cols=self.get_fxconv_cols('equity'))
            # if self.get_fxconv_cols('index') is not None:
            #     df_index = self.convert_fx(df_data=df_index,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                                cols=self.get_fxconv_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols():
            df_equity.loc[:, pair[0]] = df_equity.loc[:, pair[0]].fillna(df_index.loc[:, pair[1]])
        for col in df_index.columns[~df_index.columns.str.endswith('_fill')]:
            if col not in df_equity.columns:
                df_equity.loc[:, col] = df_index.loc[:, col]
        return df_equity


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
        elif asset_class == 'equity':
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
        elif asset_class == 'equity':
            return ['GLD US Equity', 'TLT US Equity']
        else:
            raise NotImplementedError

    def get_safe_colnames(
            self,
            asset_class: str
    ) -> list:
        assert self.base_curr in [CurrencyType.EUR, CurrencyType.USD]
        if asset_class == 'equity':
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

        df_equity = self.get_saved_bbg_equity_rets()[self.get_safe_cols('equity')]
        df_equity.columns = self.get_safe_colnames(asset_class='equity')
        df_index = self.get_saved_bbg_index_rets()[self.get_safe_cols('index')]
        df_index.columns = self.get_safe_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            if self.get_fxconv_eur_safe_cols('equity') is not None:
                df_equity = self.convert_fx(df_data=df_equity,
                                         df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                         cols=self.get_fxconv_eur_safe_cols('equity'))
            if self.get_fxconv_eur_safe_cols('index') is not None:
                df_index = self.convert_fx(df_data=df_index,
                                           df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
                                           cols=self.get_fxconv_eur_safe_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass
        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols_safe():
            tmp = df_equity.loc[:, [pair[0]]].join(df_index.loc[:, pair[1]], how='outer')
            tmp.loc[:, pair[0]] = tmp.loc[:, pair[0]].fillna(tmp.loc[:, pair[1]])
            df_equity.loc[:, pair[0]] = tmp.loc[:, pair[0]]
            df_index = df_index.drop(columns=pair[1])
        return df_equity.join(df_index, how='outer')

    def get_safe_rets_bt(self) -> pd.DataFrame:
        import ipdb
        ipdb.set_trace()

        df_equity = self.get_saved_bbg_equity_rets()[self.get_safe_cols('equity')]
        df_equity.columns = self.get_safe_colnames(asset_class='equity')
        df_index = self.get_saved_bbg_index_rets()[self.get_safe_cols('index')]
        df_index.columns = self.get_safe_colnames(asset_class='index')
        if self.base_curr == CurrencyType.EUR:
            raise NotImplementedError
            # if self.get_fxconv_eur_safe_cols('equity') is not None:
            #     df_equity = self.convert_fx(df_data=df_equity,
            #                              df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                              cols=self.get_fxconv_eur_safe_cols('equity'))
            # if self.get_fxconv_eur_safe_cols('index') is not None:
            #     df_index = self.convert_fx(df_data=df_index,
            #                                df_fx=self.get_saved_bbg_index_rets()[['USDEUR Curncy']],
            #                                cols=self.get_fxconv_eur_safe_cols('index'))
        elif self.base_curr == CurrencyType.USD:
            pass

        else:
            raise NotImplementedError
        for pair in self.get_indexfill_cols_safe():
            tmp = df_equity.loc[:, [pair[0]]].join(df_index.loc[:, pair[1]], how='outer')
            tmp.loc[:, pair[0]] = tmp.loc[:, pair[0]].fillna(tmp.loc[:, pair[1]])
            df_equity.loc[:, pair[0]] = tmp.loc[:, pair[0]]
            df_index = df_index.drop(columns=pair[1])
        return df_equity.join(df_index, how='outer')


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
        df['Mnet'] = df['M'].sub(self.man_fees / 12)
        df['Mnet'].loc[df['Mnet'] > 0] = df['Mnet'].loc[df['Mnet'] > 0].mul(1 - self.perf_fees)
        df['fee'] = df['M'] - df['Mnet']
        df['Argan Net EUR'] = df['Argan Net EUR'] - df['fee'].fillna(0)
        df = df.drop(columns=['M', 'Mnet', 'fee'])
        assert (df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1)).add(1).cumprod().tail(1).iloc[0, 0] <= \
                df.add(1).cumprod().tail(1).iloc[0, 0] + 0.00001).all().all()
        assert (df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1)).add(1).cumprod().tail(1).iloc[0, 0] >= \
                df.add(1).cumprod().tail(1).iloc[0, 0] - 0.00001).all().all()
        df = df.resample('B').agg(lambda x: x.add(1).cumprod().sub(1).tail(1))
        # TODO: eerst naar USD converteren, dan naar EUR met USD AC en dan vergelijke
        return df

    def load_old_bt(
            self
    ) -> pd.DataFrame:
        if self.base_curr == CurrencyType.EUR:
            load_str = './data/15_175_025_0.15_0.4_0.01_075usd01gld06tlt0jpy015chf015_vol_scaleFalseF_USD_full_tmp.xlsx'
        elif self.base_curr == CurrencyType.USD:
            load_str = './data/15_175_025_0.15_0.4_0.01_075usd01gld06tlt0jpy015chf015_vol_scaleFalseT_EUR_full--USE.xlsx'
        else:
            raise ValueError(f"Base currency {self.base_curr} not supported")
        df_old = pd.read_excel(load_str, sheet_name='annual_tables')
        df_old = df_old.stack().reset_index()[[0]].div(100)
        df_old.index = pd.date_range(start='2005', end='2025', freq='M')
        ipdb.set_trace()

    def get_live_rets_eur_m(
            self,
            incl_bt: bool = False,
    ) -> pd.DataFrame:
        live_rets_eur = [(9.6658607 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (11.8323096 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (-4.0058474 - (self.man_fees * 100 / 12)),
                         (-0.5836426 - (self.man_fees * 100 / 12)),
                         (-0.8307866 - (self.man_fees * 100 / 12)),
                         (0.69 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (7.52 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (2.91 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees)]
        argan_net_eur_m = live_rets_eur + [0.18, -0.03, -4.68, -3.98,
                                           7.15, 3.54, 2.57, -0.33, 7.01, 6.5, -0.78, -1.93, 1.90, -1.54, -7.81, 14.79,
                                           10.58]
        df_argan = pd.DataFrame(argan_net_eur_m,
                                index=pd.date_range(start='2024-05', freq='M', end='2026-06'),
                                columns=['Argan Net EUR'])
        df_argan = df_argan.div(100)
        if incl_bt:
            df_old = self.load_old_bt()
            ipdb.set_trace()
            df_out = df_argan.df_rets.join(df_old, how='outer')
            df_out['Argan Net EUR'] = df_out['Argan Net EUR'].fillna(df_out[0])
            df_out = df_out.drop(columns=[0])
        return df_argan

    def get_live_rets_usd_m(
            self,
    ) -> pd.DataFrame:
        live_rets_usd = [(11.54 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (10.44 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (-3 - (self.man_fees / 12)),
                         (1.45 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (-0.04 - (self.man_fees / 12)),
                         (-1.59 - (self.man_fees / 12)),
                         (4.5 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees),
                         (0.81 - (self.man_fees * 100 / 12)) * (1 - self.perf_fees)]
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
        df_kurosh = self.open_statements_('kurosh')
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
        df_fx = df_fx.get_saved_bbg_data('index')['EURUSD Curncy'] \
            .resample('B').ffill().dropna()
        df_out = df_eur.join(df_fx, how='outer')
        df_out = df_out.loc[df_out.dropna().index[0]:df_out.dropna().index[-1], :]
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


