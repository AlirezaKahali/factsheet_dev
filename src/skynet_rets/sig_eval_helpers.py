import ipdb
import pandas as pd
from typing import Union, Tuple, List, Dict
import scipy.stats as ss
from statsmodels.stats.stattools import robust_skewness, robust_kurtosis
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             mean_squared_log_error, mean_absolute_percentage_error,
                             median_absolute_error, max_error, explained_variance_score,
                             )

from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from typing_extensions import Self


import src.priv_data_utils.data_pull_utils as dp
from src.priv_utils import to_integer, logger_setup, check_datasufficiency_dataframe
from importlib import reload
import src.priv_sig_eval.returns_eval as reteval
from src.new_returns.timeseries_utils import convert_b_freq, convert_m_freq, annualize_freq
from src.new_returns.enums import (CurrencyType, FreqType,
                                 DerivedDataTypeLevel1, DerivedDataTypeLevel2)
import src.new_returns.quality_utils as qu

from src.priv_cv_utils.cv_helpers import compute_splits_paths, determine_embargo, purged_comb_splits, stitch_subsamples
from tqdm import tqdm

from src.priv_data_utils.data_pull_utils import BBGData
from scipy.stats.mstats import winsorize

reload(dp)
reload(dp)
import numpy as np
import vectorbtpro as vbt

reload(reteval)
import plotly.io as pio

from pycm import *
from riskfolio import RiskFunctions as rk
import datetime
from dateutil.relativedelta import relativedelta
import logging
import warnings

from os.path import dirname, join, abspath
from pathlib import Path
log_path = dirname(Path('__file__').parent.absolute()).replace('\\src', '')
logger = logger_setup('__name__', logging.DEBUG, join(log_path, 'logs\\'))

class FactorRets:
    """

    """

    def __init__(
            self,
            start_date: int = 19000101,
            end_date: int = to_integer(datetime.date.today()),
            freq: str = 'M'
    ) -> None:
        if freq not in ['M', 'B']:
            raise Exception(" frequency not known")
        self.start_date = start_date
        self.end_date = end_date
        self.start_date_dt = pd.to_datetime(str(start_date))
        self.end_date_dt = pd.to_datetime(str(end_date))
        self.freq = freq
        self.full_bbg_dat = None

    def get_fact_rets(
            self,
            source: str = 'ff',  # ff or bbg
            tickers: list = None,
            tickers_rf: list = None,
            input_folder: str = "C:/Users/AlirezaKahali/PycharmProjects/pythonProjectsRepo/Projects/input/",
            file_name: str = 'F-F_Research_Data_5_Factors_2x3',
            ff_cols=None
    ) -> pd.DataFrame:
        if source == 'ff' and (input_folder is None or file_name is None):
            raise Exception("source is ff, but no input folder or file_name given")
        if source == 'bbg' and (tickers is None):
            raise Exception("source is bbg, but no tickers given")
        if source == 'ff':
            if ff_cols is None:
                ff_cols = ['Mkt-RF', 'RF', 'SMB', 'HML', 'RMW', 'CMA']
            if self.freq == 'B':
                pull_str = input_folder + file_name + '_daily.xlsx'
                data = pd.read_excel(pull_str)
                date_index = pd.to_datetime(data['date'].astype('str'))
            elif self.freq == 'M':
                pull_str = input_folder + file_name + '.xlsx'
                data = pd.read_excel(pull_str)
                date_index = pd.to_datetime(data['date'].astype('str'), format='%Y%m')
                date_index = pd.date_range(start=date_index.iloc[0],
                                           end=date_index.iloc[-1] + relativedelta(months=1), freq='M')
            else:
                raise Exception("frequency for fama french factors unknown")
            ret_data = data.set_index(date_index).drop(columns='date').loc[self.start_date_dt:self.end_date_dt,
                       ff_cols].div(
                100)
            return ret_data
        elif source == 'bbg':
            if tickers_rf is None:
                tickers_rf = ['GB03 Govt']
            full_dat = BBGData(start_date=self.start_date, end_date=self.end_date, resample_freq=self.freq) \
                .get_ticker_table(tickers=tickers + tickers_rf, fields=['PX_LAST'], col_naming='ticker')
            self.full_bbg_dat = full_dat
            if self.freq == 'M':
                to_div = 12
            elif self.freq == 'B':
                to_div = 252
            else:
                raise ("dont have a frequency for division for the bg factors")
            rf_rets = full_dat[tickers_rf].div(100 * to_div)
            fact_rets = full_dat.drop(tickers_rf, axis=1).pct_change()
            fact_rets = fact_rets.join(rf_rets)
            return fact_rets
        else:
            raise Exception("source for factor benchmark is either ff or bbg")

    def get_eqt_facts(
            self,
            source: str = 'ff',  # ff or bbg
            input_folder: str = "C:/Users/AlirezaKahali/PycharmProjects/pythonProjectsRepo/Projects/input/",
            file_name: str = 'F-F_Research_Data_5_Factors_2x3',
            ff_cols: bool = None,
            bbg_bench: str = None
    ) -> pd.DataFrame:
        if source == 'ff':
            return self.get_fact_rets(source='ff', input_folder=input_folder, file_name=file_name, ff_cols=ff_cols)
        elif source == 'bbg':
            df_tickers = pd.DataFrame(
                data={'EM': 'NDUEEGF Index', 'growth': 'M1WO000G Index', 'value': 'M1WO000V Index',
                      'small': 'NCUDWI Index', 'large': 'M1WOLC Index', 'momentum': 'M1WOMOM Index',
                      'quality': 'M1WOQU Index'}, index=['fact_tickers']).T
            tickers = list(df_tickers['fact_tickers'].values)
            if bbg_bench is not None:
                tickers = tickers + [bbg_bench]
            fact_rets = self.get_fact_rets(source='bbg', tickers=tickers, tickers_rf=['GB03 Govt'])
            fact_rets['SMB'] = fact_rets['NCUDWI Index'] - fact_rets['M1WOLC Index']
            fact_rets['HML'] = fact_rets['M1WO000V Index'] - fact_rets['M1WO000G Index']
            fact_rets['EM'] = fact_rets['NDUEEGF Index'] - fact_rets['GB03 Govt']
            fact_rets['qual'] = fact_rets['M1WOQU Index'] - fact_rets['GB03 Govt']
            fact_rets['momentum'] = fact_rets['M1WOMOM Index'] - fact_rets['GB03 Govt']
            fact_rets['bench'] = fact_rets[bbg_bench] - fact_rets['GB03 Govt']
            cols = ['bench', 'SMB', 'HML', 'EM', 'qual', 'momentum', 'GB03 Govt', bbg_bench]
            return fact_rets[cols]
        else:
            raise Exception("source for factor benchmark is either ff or bbg")

    @staticmethod
    def get_tim_rets(
            fact_rets: pd.DataFrame,
    ) -> pd.DataFrame:
        tim_rets = fact_rets.mul(-1)
        tim_rets.columns = tim_rets.columns + '_timing'
        tim_rets = tim_rets[tim_rets >= 0].fillna(0)
        return tim_rets


class Stationarity:

    def __init__(
            self,
            kpss_lags: Union[str, int] = 'auto',
            kpss_param: str = 'c',
            kpss_thresh: int = 0.05,
            adf_max_lag: int = None,
            adf_param: str = 'n',  # {“c”,”ct”,”ctt”,”n”}
            adf_auto_lag: str = 'AIC',  # {“AIC”, “BIC”, “t-stat”, None}
            adf_thresh: int = 0.5,

    ) -> None:
        """
        :param kpss_lags:
        :param kpss_param: , #assuming signals are transformed first, they wont
        #include a trend, and this gives highrer power, can be 'ct'
        :param kpss_thresh: under the null of stationarity: reject if value and kpss specification,
        # reject the hyporhesis when the value obseverved has less than 50% probability of being
        # obseved in the The p-values that are interpolated from Table 1 of Kwiatkowski et al. (1992).
        If the computed statistic is outside the table of critical values, then a warning message is generated
        :param adf_max_lag:
        :param adf_param:
        # assume no linear or stochastic trend because series are transformed first,
        # higher power, higher bias when specification is should include trends
        :param adf_auto_lag:
        :param adf_thresh:
        # under the null of unit root and the sadf specification,
        # reject the hyporhesis when the value obseverved has less than 50% probability of being
        # obseved in the asymptotic adf distribution.
        """
        self.kpss_lags = kpss_lags
        self.kpss_param = kpss_param
        self.kpss_thresh = kpss_thresh
        self.adf_max_lag = adf_max_lag
        self.adf_auto_lag = adf_auto_lag
        self.adf_param = adf_param
        self.adf_thresh = adf_thresh

    def stat_test(
            self,
            df_in: Union[pd.DataFrame, pd.Series],
            use_obj_params: bool = True,
            kpss_dict: dict = None,
            adf_dict: dict = None,
            return_all: bool = False,
            **kwargs
    ) -> Union[pd.DataFrame, list]:
        if isinstance(df_in, pd.Series):
            col_name = [df_in.name]
        elif isinstance(df_in, pd.DataFrame):
            col_name = df_in.columns
        else:
            raise Exception("input can only be df or series")
        if use_obj_params:
            adf_max_lag = self.adf_max_lag
            adf_auto_lag = self.adf_auto_lag
            adf_param = self.adf_param
            kpss_lags = self.kpss_lags
            kpss_param = self.kpss_param
            # adf_thresh = self.adf_thresh
        else:
            if kpss_dict is None or adf_dict is None:
                raise Exception(" no kpss or adf dict given")
            adf_max_lag = adf_dict['adf_max_lag']
            adf_auto_lag = adf_dict['adf_auto_lag']
            adf_param = adf_dict['adf_param']
            kpss_lags = kpss_dict['kpss_lags']
            kpss_param = kpss_dict['kpss_param']
            # adf_thresh = adf_dict['adf_thresh']
        kpss_test = kpss(df_in.dropna(), nlags=kpss_lags, regression=kpss_param)
        unit_root = adfuller(df_in.dropna(), maxlag=adf_max_lag, autolag=adf_auto_lag,
                             regression=adf_param, **kwargs)
        if return_all:
            return [kpss_test, unit_root]
        else:
            return pd.DataFrame([unit_root[1], kpss_test[1]], columns=col_name, index=['adf', 'kpss'])

    def stat_test_df(
            self,
            df_in: Union[pd.DataFrame, pd.Series],
            use_obj_params: bool = True,
            kpss_dict: dict = None,
            adf_dict: dict = None,
            return_all: bool = False,
            **kwargs
    ):

        stat_list = []
        for col in df_in:
            stat_list.append(self.stat_test(df_in[col], use_obj_params=use_obj_params, kpss_dict=kpss_dict,
                                            adf_dict=adf_dict, return_all=return_all, **kwargs))
        if return_all:
            return stat_list
        else:
            return pd.concat(stat_list, axis=1)

    def stationary_filter(
            self,
            df_in: Union[pd.DataFrame, pd.Series],
            use_obj_params: bool = True,
            kpss_dict: dict = None,
            adf_dict: dict = None,
            **kwargs
    ):
        if use_obj_params:
            kpss_thresh = self.kpss_thresh
            adf_thresh = self.adf_thresh
        else:
            kpss_thresh = kpss_dict['kpss_thresh']
            adf_thresh = adf_dict['adf_thresh']

        df_res = self.stat_test_df(df_in, use_obj_params=use_obj_params, kpss_dict=kpss_dict,
                                   adf_dict=adf_dict, return_all=False, **kwargs).T
        stay_sigs = df_res[(df_res['adf'] <= adf_thresh) & (df_res['kpss'] >= kpss_thresh)]
        remove_sigs = df_res[(df_res['adf'] > adf_thresh) | (df_res['kpss'] < kpss_thresh)]
        return stay_sigs, remove_sigs

        # ### drop highly likely non-stationary signals ########## ########## ########## ########## ########## ##########
        # stationary_df = ts_test.adf_test_all(strategy_df, regression_param=adf_specification)
        # strategy_df = strategy_df[
        #     stationary_df.loc[stationary_df['pValue'] < stationary_threshold, :].Variable.to_list()]
        # print(
        #     'removed the following where non-stationarity cannot be rejected with MacKinnon”s (1994, 2010) approximate p-value >= {}: '.format(
        #         stationary_threshold),
        #     stationary_df[stationary_df['pValue'] >= stationary_threshold][['Variable', 'pValue', 'test_statistic']])
        # print('---------------------------need to add plots of ACF, and seasonality here------------------------------')
        # pass

    # def Variance ratio tests:

    # def _coint_check(test):
    #     trace_nr_95 = 'cannot reject any'
    #     eigen_nr_95 = 'cannot reject any'
    #     for i in range(test.cvt.shape[0]):
    #         if test.lr1[i] < test.cvt[i, 1]:
    #             trace_nr_95 = i  # at most i cointegrating vectors
    #         if test.lr2[i] < test.cvm[i, 1]:
    #             eigen_nr_95 = i  # at most i cointegrating vectors
    #     print('nr of coint relations at 95% conf according to trace test is {}'.format(trace_nr_95))
    #     print('nr of coint relations at 95% conf according to eigen test is {}'.format(eigen_nr_95))
    #
    # def jo_test(df, feats_dict):
    #     # reject all appear all stationary
    #     # reject no cointegrating relationship
    #     for feats in feats_dict:
    #         test = coint_johansen(df[feats_dict[feats]], 0, 1)
    #         print('feat set: {} with length {} is {}'.format(feats, len(feats_dict[feats]), feats_dict[feats]))
    #         _coint_check(test)
    #
    #
    # def adftest_multipledf(list_of_df):
    #     """
    #     Function that enables applying augmented_dicky_fuller_test function on multiple priv_data frames altogether
    #     :param list_of_df: list input containing various priv_data frames on which the test has to be applied
    #     :return:a priv_data frame that contains the result of adf test
    #     """
    #     for i in range(len(list_of_df)):
    #         output_df = adf_test_all(list_of_df[i])
    #         if i == 0:
    #             output_df_final = output_df
    #         else:
    #             output_df_final = _pd.concat([output_df_final, output_df], ignore_index=True)
    #     return output_df_final
    #

    #


class SignalEval:
    """
    r
    rets, rets_ann, sharpe_ann, vol_ann, upi_ann, uci_ann,
    all in diffs
    information ratio_ann, act rets_ann, act vol_ann

    man up market up TP
    man up market down TN
    man down market up FN
    man down market down FP

    compute the whole accuracy thing, allow numba,
    compute the whole risk adjusted thing, allow numba
    allow it all to go on a rolling basisa as well

    """

    def __init__(
            self,
            df_rets: pd.DataFrame,
            df_rets_bench: pd.DataFrame = None,
            freq: str = 'M',
            purged_resample_pars: dict = None,
            ret_pars: dict = None,
            acc_pars: dict = None,
            alpha: float = 0.05,
            rounding: int = None,
            df_rf_rets: pd.DataFrame = None,
            log_rets: bool = False
    ) -> None:
        self.purged_resample_pars = purged_resample_pars
        self.ret_pars = ret_pars
        self.acc_pars = acc_pars
        self.alpha = alpha
        if freq == 'M':
            self.ret_obs_per_year = 12
            self.dd_freq = 'm'
            self.freq_type = FreqType.M
        elif freq == 'W':
            self.ret_obs_per_year = 52
            self.dd_freq = 'w'
            self.freq_type = FreqType.W
        elif freq == 'B':
            self.ret_obs_per_year = 252
            self.dd_freq = 'b'
            self.freq_type = FreqType.B
        else:
            raise Exception(f"freq of {freq} not implemented yet for signal eval")
        self.freq = freq
        self.df_rets = df_rets
        self.df_rets_bench = df_rets_bench
        self.expost_retperf = None
        self.rounding = rounding
        self.log_rets = log_rets
        if df_rf_rets is not None:
            self.rf_rets = df_rf_rets
        else:
            self.rf_rets = None
        if self.df_rets_bench is not None:
            if self.rf_rets is not None:
                self.freqs_in = BBGData().gen_freq_multi(self.df_rets.join(self.df_rets_bench, how='outer')\
                                                         .join(self.rf_rets, how='outer'), multi_freq=True)
            else:
                self.freqs_in = BBGData().gen_freq_multi(self.df_rets.join(self.df_rets_bench, how='outer'),
                                                         multi_freq=True)
        else:
            if self.rf_rets is not None:
                self.freqs_in = BBGData().gen_freq_multi(self.df_rets.join(self.rf_rets, how='outer'), multi_freq=True)
            else:
                self.freqs_in = BBGData().gen_freq_multi(self.df_rets, multi_freq=True)

        assert (self.freqs_in['freqs'] == self.freq).all(), \
            "freqs in df_rets, df_rets_bench and rf_rets should be the same as freq_out"
        print("add options from performance analytics package R, priv_data cleaning, adjustments etc.")


    def get_log_rets(
            self,
            df_input: pd.DataFrame
    ) -> pd.DataFrame:
        return df_input.add(1).apply(np.log)

    def transform_rets(
            self,
            df_rets: pd.DataFrame,
            log: bool = True
    ) -> pd.DataFrame:
        if log:
            df_rets = df_rets.apply(np.exp).sub(1)
        else:
            df_rets = df_rets.add(1).apply(np.log)
        return df_rets

    def calculate_annualized_returns(
            self,
            input_df: pd.DataFrame,
            log_rets: bool = False,
    ) -> pd.DataFrame:
        """
        """
        # check_datasufficiency_dataframe(input=input_df, min_length=self.ret_obs_per_year)
        input_df = input_df.copy()
        # Apparently python fails with fractional powers of negative numbers
        if log_rets:
            compounded_index = input_df.add(1).apply(np.log).cumsum().tail(1).T
            ret = self.ret_obs_per_year / len(input_df.index) * compounded_index
            comp_col = ['log_terminal_ret']
            ret_col = ['log_ann_returns']
        else:
            compounded_index = input_df.add(1).cumprod().tail(1).T
            ret = (np.sign(compounded_index) * np.float_power(compounded_index.abs(),
                                                              self.ret_obs_per_year / len(input_df.index))) - 1
            comp_col = ['terminal_ret']
            ret_col = ['ann_returns']
        compounded_index.columns.name = None
        compounded_index.columns = comp_col
        ret = ret.values[0]
        compounded_index[ret_col] = ret

        return compounded_index

    def calculate_hist_vol(
            self,
            input_df,
            pred_horizon: int = 12,
            emv: bool = False,
            emv_window: int = None,
            verbose: bool = True,
            acf_lag_overrride: int = None
    ) -> pd.DataFrame:
        """
        The function calculates annualized historical volatility.
        Apart from annulazed sd of returns, the function also returns vol adjusted for autocorrelation using the method
        suggested by Andrew Lo : https://www.researchgate.net/publication/228139699_The_Statistics_of_Sharpe_Ratios

        :param input_df: priv_data frame with return series
        :param pred_horizon: return frequency. e.g. 12 for monthly annualized, 52 for weekly annualized, 60 for monthly 5 years
        in other words the time aggregation or the q in lo's paper
        :return: the dataframe that contains annualized volatility both adjusted for auto correlation and unadjusted one.
        """
        # input validation; checking if non-NA priv_data points are at least equal to the pred horizon
        # check_datasufficiency_dataframe(input=input_df, min_length=pred_horizon + 1)
        if isinstance(input_df, pd.Series):
            input_df = input_df.to_frame()
        elif isinstance(input_df, pd.DataFrame):
            pass
        else:
            raise ValueError('input_df should be a pandas series or a pandas dataframe')
        if emv:
            if emv_window is None:
                if pred_horizon < len(input_df.index):
                    emv_window = pred_horizon
                else:
                    emv_window = len(input_df.index) - 1
        if acf_lag_overrride is not None:
            raise Exception("wrong implementation, double check this")
            acf_lags = acf_lag_overrride
        else:
            if pred_horizon < len(input_df.index):
                acf_lags = 7
            else:
                raise Exception("wrong implementation, double check this")
                acf_lags = len(input_df.index) - 1
        input_df = input_df.copy()
        output_df = pd.DataFrame(acf(input_df.iloc[:, [0]].dropna(), nlags=acf_lags, fft=False),
                                 columns=[input_df.columns[0]])
        if len(input_df.columns) >= 2:
            for i in range(1, len(input_df.columns)):
                output_df = pd.merge(output_df,
                                     pd.DataFrame(acf(input_df.iloc[:, [i]].dropna(), nlags=acf_lags, fft=False),
                                                  columns=[input_df.columns[i]]), left_index=True,
                                     right_index=True)
        output_df = output_df.iloc[1:len(output_df.index) - 1, :]
        output_df['weight'] = np.arange(acf_lags - 1, 0, -1)
        logger.debug('\t' + output_df.to_string().replace('\n', '\n\t'))
        logger.debug('used for autocorrelation adjustment')
        if emv:
            #TODO: this could be improved
            if verbose:
                logger.debug(
                    "###runing acf adjusted exponentially weihgted variance, derive this formula"
                    "q*ewm(sig2)+2*sig2*sum((q-k) * rho_k * (1-a)^k ###")
                logger.debug(
                    "check is ewm is correct in pandas https://stackoverflow.com/questions/58012189/is-there-a-way-to-get-pandas-ewm-to-function-on-fixed-windows")
                logger.debug("https://github.com/pandas-dev/pandas/issues/13638")
                logger.debug(
                    "###using a different ewm weighitng approximation for the acf weights (statsmodels) and var estimation (pandas)")
            #TODO: super super inefficient split weighitn function and ewm
            vars = input_df.ewm(span=emv_window, min_periods=emv_window).var().dropna().tail(1)
            fit1 = SimpleExpSmoothing(output_df['weight'], initialization_method=None).fit(
                smoothing_level=1 - 1 / emv_window, optimized=False)
            exp_weights = list(1 / (fit1.fittedvalues / output_df['weight']))
            output_df['weight'] = output_df['weight'] * exp_weights
        else:
            vars = input_df.var()
        output_df = output_df.multiply(output_df['weight'], axis='index')
        output_df = output_df.drop(columns=['weight'])
        output = pd.concat([output_df.sum(), vars.T], axis=1)
        output['adjusted_vol'] = np.sqrt(output[output.columns[1]] * 2 * output[output.columns[0]] +
                                         pred_horizon * output[output.columns[1]])
        output['vol'] = np.sqrt(pred_horizon * output[output.columns[1]])
        # ipdb.set_trace()
        return output[['adjusted_vol', 'vol']]

    # def calculate_hist_vol2(
    #         self,
    #         input_df,
    #         pred_horizon: int = 12,
    #         verbose: bool = True,
    #         acf_lag_override: int = None
    # ) -> pd.DataFrame:
    #     """
    #     Compute horizon-scaled volatility and Lo-adjusted volatility.
    #
    #     pred_horizon = q in Lo (2002).
    #     For monthly returns:
    #       q=12 -> 1-year horizon volatility
    #       q=60 -> 5-year horizon volatility
    #     """
    #
    #     if isinstance(input_df, pd.Series):
    #         input_df = input_df.to_frame()
    #     elif not isinstance(input_df, pd.DataFrame):
    #         raise ValueError("input_df should be a pandas Series or DataFrame")
    #
    #     input_df = input_df.copy()
    #     results = []
    #
    #     for col in input_df.columns:
    #         x = input_df[col].dropna().astype(float)
    #
    #         if len(x) < 2:
    #             results.append((col, np.nan, np.nan))
    #             continue
    #
    #         # Number of nonzero autocorrelation lags to use
    #         if acf_lag_override is None:
    #             max_lag = min(pred_horizon - 1, len(x) - 1)
    #         else:
    #             raise Exception("wrong implementation, double check this")
    #             max_lag = min(acf_lag_override, pred_horizon - 1, len(x) - 1)
    #
    #         var_1 = x.var(ddof=1)
    #
    #         if max_lag > 0:
    #             rho = acf(x, nlags=max_lag, fft=False)[1:max_lag + 1]
    #             weights = pred_horizon - np.arange(1, max_lag + 1)
    #             weighted_rho_sum = np.sum(weights * rho)
    #         else:
    #             raise Exception("wrong implementation, double check this")
    #             weighted_rho_sum = 0.0
    #
    #         vol = np.sqrt(pred_horizon * var_1)
    #
    #         adj_var = var_1 * (pred_horizon + 2.0 * weighted_rho_sum)
    #         adj_var = max(adj_var, 0.0)  # protect against small-sample noise
    #         adjusted_vol = np.sqrt(adj_var)
    #
    #         results.append((col, adjusted_vol, vol))
    #
    #     output = pd.DataFrame(results, columns=["series", "adjusted_vol", "vol"]).set_index("series")
    #     return output

    def calculate_hist_vol_FP(
            self,
            emv: bool = False,
            emv_window_days: int = None,
            acf_lag_overrride: int = None
    ) -> pd.DataFrame:
        if emv:
            assert emv_window_days is not None, "lookback_window must be provided for emv calculation"
            emv_window = int(np.ceil(emv_window_days * convert_b_freq(self.freq_type)))
        else:
            emv_window = None
        input_df = self.df_rets
        pred_horizon = self.ret_obs_per_year #time aggregation
        return self.calculate_hist_vol(input_df, pred_horizon, emv, emv_window, acf_lag_overrride=acf_lag_overrride)

    def tmp_slow_roll(
            self,
            df: pd.DataFrame,
            pred_horizon: int,
            emv: bool = False,
            emv_window_days: int = None,
            acf_lag_overrride: int = None
    ) -> pd.DataFrame:
        #TODO: super dumb and inefficient way to do this, fix it!
        use_col = ['adjusted_vol']
        assert isinstance(df, pd.DataFrame), "df must be a dataframe"
        assert len(df.columns) == 1, "df must be a dataframe with one column"
        output_df = []
        roll_list = list(df.rolling(emv_window_days))
        pbar = tqdm(roll_list, total=len(roll_list), desc='running acf adjusted exponentially weihgted vol')
        for roll_df in pbar:
            if roll_df.shape[0] >= emv_window_days:
                tmp = self.calculate_hist_vol(roll_df, pred_horizon, emv=emv, emv_window=emv_window_days,
                                              acf_lag_overrride=acf_lag_overrride)[use_col].T
                tmp.index = [roll_df.index[-1]]
                output_df.append(tmp)

        return pd.concat(output_df, axis=0)

    def calculate_hist_vol_rolling(
            self,
            adjusted: bool = True,
            emv: bool = False,
            emv_window_days: int = None,
            acf_lag_overrride: int = None,
            vol_excl_dates: List[str] = None,
            winsor_limits: tuple = None #(0.05, 0.05)
    ) -> pd.DataFrame:
        assert emv_window_days is not None, "lookback_window must be provided for emv calculation"
        emv_window = int(np.ceil(emv_window_days * convert_b_freq(self.freq_type)))
        input_df = self.df_rets
        pred_horizon = self.ret_obs_per_year
        if vol_excl_dates is not None:
            raise NotImplementedError("use winsorize instead")
            if len(vol_excl_dates) == 1:
                print('check if the provided vol_exclusion dates is correct')
                # ipdb.set_trace()
                input_df.loc[vol_excl_dates[0], :] = input_df.shift(1).loc[vol_excl_dates[0], :] * -1
            else:
                raise ValueError("larger list needs to be reviewed if it works as is")
        if winsor_limits is not None:
            ipdb.set_trace()
            input_df = input_df.apply(lambda x: winsorize(x, limits=winsor_limits))
        if adjusted:
            raise NotImplementedError("this needs to be reviewed")
            output = []
            for col in input_df.columns:
                tmp_df = input_df.loc[input_df[col].dropna().index[0]:, [col]]
                output.append(self.tmp_slow_roll(tmp_df, pred_horizon, emv=emv, emv_window_days=emv_window,
                                         acf_lag_overrride=acf_lag_overrride))

            return pd.concat(output, axis=1, join='outer')
        else:
            if emv:
                return input_df.apply(lambda x: x[x.dropna().index[0]:]
                                      .ewm(span=emv_window, min_periods=emv_window).std() * np.sqrt(pred_horizon))
            else:
                return input_df.apply(lambda x: x[x.dropna().index[0]:]
                                      .rolling(emv_window).std() * np.sqrt(pred_horizon))

    def minimum_track_record_length(
            self,
            observed_sr: float, benchmark_sr: float,
            skewness_of_returns: float = 0,
            kurtosis_of_returns: float = 3
    ) -> float:
        """
        Calculates the minimum track record length (MinTRL) - "How long should a track
        record be in order to have statistical confidence that its Sharpe ratio is above
        a given threshold?”

        If a track record is shorter than MinTRL, we do not  have  enough  confidence
        that  the  observed Sharpe ratio ̂is above the designated Sharpe ratio threshold.

        MinTRLis expressed in terms of number of observations, not annual or calendar terms.

        :param observed_sr: (float) Sharpe ratio that is being tested.
        :param benchmark_sr: (float) Sharpe ratio to which observed_SR is tested against.
        :param skewness_of_returns: (float) Skewness of returns (0 by default).
        :param kurtosis_of_returns: (float) Kurtosis of returns (3 by default).
        :param alpha: (float) Desired significance level (0.05 by default).
        :return: (float) Minimum number of track records.
        """

        track_rec_length = 1 + (1 - skewness_of_returns * observed_sr +
                                (kurtosis_of_returns - 1) / 4 * observed_sr ** 2) * \
                           (ss.norm.ppf(1 - self.alpha) / (observed_sr - benchmark_sr)) ** (2)

        return track_rec_length

    def calculate_return_skewness(
            self,
            input_df: pd.DataFrame,
            print_sample: bool = True,
            min_length: int = 12
            #Tae-Hwan Kim and Halbert White, “On more robust estimation of skewness and kurtosis,”
            # Finance Research Letters, vol. 1, pp. 56-73, March 2004. lowest they use N = 50, we use 25
    ) -> pd.DataFrame:
        """
        This function calculates the skew of a return series based on
        "On More Robust Estimation of Skewness and Kurtosis: Simulation and
        Application to the S&P500 Index, Kim and White. (2003)"
        :param input_df: dataframe containing the return series
        :returns: a dataframe containing skewness of each column along with its name
        """
        input_df = input_df.copy()
        if print_sample:
            logger.debug(f"sample size for {input_df.columns.values} skewness is {input_df.shape}")
        out = pd.DataFrame(robust_skewness(input_df), columns=input_df.columns,
                           index=['standard_skw', 'quartiles_skw', 'mean_med_absd_skw', 'mean_med_std_skw']).T
        out['robust_skw'] = out.drop('standard_skw', axis=1).mean(axis=1)
        if input_df.shape[0] < min_length:
            out.loc[:, out.columns] = np.nan
        return out

    def calculate_return_kurtosis(
            self,
            input_df: pd.DataFrame,
            ab: tuple = (5.0, 50.0),
            dg: tuple = (2.5, 25.0),
            excess: bool = False,
            print_sample: bool = True,
            min_length: int = 12
            # Tae-Hwan Kim and Halbert White, “On more robust estimation of skewness and kurtosis,”
            # Finance Research Letters, vol. 1, pp. 56-73, March 2004. lowest they use N = 50, we use 25
    ) -> pd.DataFrame:
        """
        This function calculates the Kurtosis of a return series
        "On More Robust Estimation of Skewness and Kurtosis: Simulation and
        Application to the S&P500 Index, Kim and White. (2003)"
        According to Hogg’s simulation experiments, a = 0.05 and b = 0.5 gave the most
        satisfactory results for Hogg exceedance (ab argument).
        Their choices for a and b are 0.025 and 0.25 for spread between high and low quantile, Crow and Siddiqui, (dg argument).
        All times 100 in the robust_kurtosis function (ab) (dg) arguments.
        :param input_df: dataframe containing the return series
        :param excess: boolean input that specififes id the output should be excess kurtosis or its total value
        :returns: a dataframe containing skewness of each column along with its name
        """
        input_df = input_df.copy()
        if print_sample:
            logger.debug(f"sample size for {input_df.columns.values} kurtosis is {input_df.shape}")
        if (input_df.squeeze().ndim == 1 and input_df.ndim != 1):
            input_df_input = input_df.iloc[:, 0]
        else:
            input_df_input = input_df
        kurt = robust_kurtosis(input_df_input, axis=0, ab=ab, dg=dg, excess=excess)
        out = pd.DataFrame(kurt, columns=input_df.columns,
                           index=['standard_kurt', 'octiles_kurt', 'exceedance_kurt', 'HL_quantiles_kurt']).T
        out['robust_kurt'] = out.drop('standard_kurt', axis=1).mean(axis=1)
        if input_df.shape[0] < min_length:
            out.loc[:, out.columns] = np.nan
        return out

    @staticmethod
    def subtract_benchmark(
            input_df: pd.DataFrame,
            benchmark_df: pd.DataFrame
    ) -> pd.DataFrame:
        input_df = input_df.copy()
        assert benchmark_df.shape[1] == 1, "bench returns should be a single column for either bench or rf"
        # df_rets_bench.index.to_series().diff().mode().iloc[0]
        freq_rets = BBGData().gen_freq_multi(input_df)['freqs'].values
        freq_bench = BBGData().gen_freq_multi(benchmark_df)['freqs'].values[0]
        assert all([i for i in freq_rets if i == freq_bench]), "bench and strategy returns should have same freq"
        df_rets_sub = input_df.join(benchmark_df, how='inner')
        df_rets_sub = df_rets_sub.drop(benchmark_df.columns, axis=1).apply(
            lambda x: x - df_rets_sub[benchmark_df.columns].values.flatten())
        return df_rets_sub

    def calculate_sharpe_ratio(
            self,
            df_rets_: pd.DataFrame,
            type: str = 'geometric',  # arithmetic,
            log_rets: bool = False,
            dropna: bool = False
    ) -> pd.DataFrame:
        df_rets_ = df_rets_.copy()
        if type == 'arithemtic':
            assert log_rets, "log returns should be used for arithmetic sharpe"
            raise NotImplementedError  # hier kun je die van vbt gebruiken
        elif type == 'geometric':
            if self.rf_rets is None:
                df_rets = df_rets_
                df_retstat = self.calculate_annualized_returns(df_rets, log_rets)
                logger.debug(f"for {df_rets.columns} no bench or rf returns provided for sharpe computation")
                if log_rets:
                    numerator = 'log_ann_returns'
                else:
                    numerator = 'ann_returns'
            else:
                assert self.rf_rets.shape[1] == 1, "only one benchmark should be provided for sharpe computation"
                rf_col = self.rf_rets.columns[0]
                df_all = df_rets_.join(self.rf_rets, how='inner')
                dq = qu.DataQualChecks(df_all, freq_out=self.freq_type, minimum_year_hist=None,
                                       max_lag_months=None, location='SignalEval')
                dq.run_alignment_checks(dropna=dropna)
                df_all = dq.df
                df_rets = df_all.drop(rf_col, axis=1)
                df_rf = df_all[[rf_col]]
                df_retstat = self.calculate_annualized_returns(df_rets, log_rets)
                df_rf_retstat = self.calculate_annualized_returns(df_rf, log_rets)
                df_rf_retstat.columns = df_rf_retstat.columns + f"_{rf_col.replace(' Index', '')}"
                df_rf_retstat.index = df_retstat.index
                df_retstat = pd.concat([df_retstat, df_rf_retstat], axis=1)
                if log_rets:
                    numerator = 'log_excess_ann_returns'
                    ret_col = 'log_ann_returns'
                    rf_col = f"log_ann_returns_{rf_col.replace(' Index', '')}"
                else:
                    numerator = 'excess_ann_returns'
                    ret_col = 'ann_returns'
                    rf_col = f"ann_returns_{rf_col.replace(' Index', '')}"
                df_retstat[numerator] = df_retstat[ret_col] - df_retstat[rf_col]
            if log_rets:
                vol_df = self.calculate_hist_vol(df_rets.add(1).apply(np.log).dropna(),
                                                 pred_horizon=self.ret_obs_per_year)
                vol_df.columns = 'log_' + vol_df.columns
            else:
                vol_df = self.calculate_hist_vol(df_rets, pred_horizon=self.ret_obs_per_year)
            output = pd.merge(df_retstat, vol_df, left_index=True, right_index=True)
            output['sharpe_ratio'] = output[numerator] / output[vol_df.columns[1]]
            output['sharpe_ratio_autocorr_adjusted'] = output[numerator] / output[vol_df.columns[0]]
            return output

    def get_rolling_sharpe_ratio(
            self,
            input_df: pd.DataFrame,
            type: str = 'geometric',  # arithmetic, uni_reg, multi_reg
    ):
        pass
        # voor arithmetic rolling vbt
        # voor geometric rolling functie hierboven

    def probabilistic_sharpe_ratio(
            self,
            observed_sr: float,
            benchmark_sr: float,
            number_of_returns: int,
            skewness_of_returns: float = 0,
            kurtosis_of_returns: float = 3
    ) -> float:
        """
        Calculates the probabilistic Sharpe ratio (PSR) that provides an adjusted estimate of SR,
        by removing the inflationary effect caused by short series with skewed and/or
        fat-tailed returns.

        Given a user-defined benchmark Sharpe ratio and an observed Sharpe ratio,
        PSR estimates the probability that SR ̂is greater than a hypothetical SR.
        - It should exceed 0.95, for the standard significance level of 5%.
        - It can be computed on absolute or relative returns.

        :param observed_sr: (float) Sharpe ratio that is observed.
        :param benchmark_sr: (float) Sharpe ratio to which observed_SR is tested against.
        :param number_of_returns: (int) Times returns are recorded for observed_SR.
        :param skewness_of_returns: (float) Skewness of returns (0 by default).
        :param kurtosis_of_returns: (float) Kurtosis of returns (3 by default).
        :return: (float) Probabilistic Sharpe ratio.
        """

        test_value = ((observed_sr - benchmark_sr) * np.sqrt(number_of_returns - 1)) / \
                     ((1 - skewness_of_returns * observed_sr + (kurtosis_of_returns - 1) / \
                       4 * observed_sr ** 2) ** (1 / 2))

        if np.isnan(test_value):
            warnings.warn('Test value is nan. Please check the input values.', UserWarning)
            return test_value

        if isinstance(test_value, complex):
            warnings.warn('Output is a complex number. You may want to check the input skewness (too high), '
                          'kurtosis (too low), or observed_sr values.', UserWarning)

        if np.isinf(test_value):
            warnings.warn('Test value is infinite. You may want to check the input skewness, '
                          'kurtosis, or observed_sr values.', UserWarning)

        probab_sr = ss.norm.cdf(test_value)

        return probab_sr

    def get_information_ratio(
            self,
            input_df_: pd.DataFrame,
            type: str = 'geometric',  # arithmetic, uni_reg, multi_reg
            log_rets: bool = False,
            dropna: bool = False
    ):
        input_df_ = input_df_.copy()
        bench_col = self.df_rets_bench.columns.values[0]
        df_all = input_df_.join(self.df_rets_bench, how='inner')

        if type == 'arithemtic':
            assert log_rets, "log returns should be used for arithmetic IR"
            raise NotImplementedError  # hier kun je die van vbt gebruiken
        elif type == 'geometric':
            dq = qu.DataQualChecks(df_all, freq_out=self.freq_type, minimum_year_hist=None,
                                   max_lag_months=None, location='SignalEval')
            dq.run_alignment_checks(dropna=dropna)
            df_all = dq.df.copy()
            df_input = df_all.drop(bench_col, axis=1)
            df_bench = df_all.loc[:, [bench_col]]
            df_retstat = self.calculate_annualized_returns(df_input, log_rets)
            if self.df_rets_bench is None:
                raise ValueError("no benchmark returns provided for information ratio computation")
            else:
                assert self.df_rets_bench.shape[1] == 1, "only one benchmark should be provided for IR computation"
            df_bench_retstat = self.calculate_annualized_returns(df_bench, log_rets)
            df_bench_retstat.columns = df_bench_retstat.columns + \
                                       f"_{bench_col.replace(' Index', '')}"
            df_bench_retstat.index = df_retstat.index
            df_retstat = pd.concat([df_retstat, df_bench_retstat], axis=1)
            if log_rets:
                df_all_log = input_df_.add(1).apply(np.log).join(self.get_log_rets(self.df_rets_bench), how='inner')
                dq = qu.DataQualChecks(df_all_log, freq_out=self.freq_type, minimum_year_hist=None,
                                       max_lag_months=None, location='SignalEval')
                dq.run_alignment_checks(dropna=dropna)
                df_all_log = dq.df.copy()
                df_input_log = df_all_log.drop(bench_col, axis=1)
                df_bench_log = df_all.loc[:, [bench_col]]
                numerator = 'log_active_returns'
                ret_col = 'log_ann_returns'
                bench_col = f"log_ann_returns_{bench_col.columns.values[0].replace(' Index', '')}"
                df_vol_rets = self.subtract_benchmark(df_input_log, df_bench_log)
                df_vol = self.calculate_hist_vol(df_vol_rets, pred_horizon=self.ret_obs_per_year)
                df_vol.columns = ['log_adjusted_TE', 'log_TE']
                df_outperf = df_vol_rets.cumsum().tail(1).values[0]
                out_perf_col = 'log_comp_active_returns'
            else:
                numerator = 'active_returns'
                ret_col = 'ann_returns'
                bench_col = f"ann_returns_{bench_col.replace(' Index', '')}"
                df_vol_rets = self.subtract_benchmark(df_input, df_bench)
                df_vol = self.calculate_hist_vol(df_vol_rets, pred_horizon=self.ret_obs_per_year)
                df_vol.columns = ['adjusted_TE', 'TE']
                df_outperf = df_vol_rets.add(1).cumprod().tail(1).sub(1).values[0]
                out_perf_col = 'comp_active_returns'
            df_retstat[numerator] = df_retstat[ret_col] - df_retstat[bench_col]
            output = pd.merge(df_retstat, df_vol, left_index=True, right_index=True)
            output['IR'] = output[numerator] / output[df_vol.columns[1]]
            output['IR_autocorr_adjusted'] = output[numerator] / output[df_vol.columns[0]]
            output[out_perf_col] = df_outperf
            return output
        elif type == 'uni_reg':
            raise NotImplementedError
        elif type == 'multi_reg':
            raise NotImplementedError

    def get_rolling_information_ratio(
            self,
            input_df: pd.DataFrame,
            type: str = 'geometric',  # arithmetic, uni_reg, multi_reg
    ):
        pass
        # voor arithmetic rolling vbt
        # voor geometric rolling functie hierboven
        # voor uni_reg rolling functie hierboven
        # voor multi_reg rolling functie hierboven

    # def get_sortino_ratio(
    #         self,
    #         input_df: pd.DataFrame,
    #         type: str = 'geometric',  # arithmetic, uni_reg, multi_reg
    # ):
    #     if type == 'arithemtic':
    #         raise NotImplementedError
    #     elif type == 'geometric':
    #         if self.rf_rets is None:
    #             logger.debug(f"for {input_df.columns} no bench or rf returns provided for sharpe computation")
    #             col_names = ['ann_returns', 'adj_vol', 'vol']
    #             col_name_wealth = 'terminal_wealth'
    #         else:
    #             assert self.rf_rets.shape[1] == 1, "only one benchmark should be provided for IR computation"
    #             df_rets = self.subtract_benchmark(input_df, self.rf_rets)
    #             col_names = ['ann_excess_returns', 'adj_excess_vol', 'excess_vol']
    #             col_name_wealth = 'terminal_excess_wealth'

    def calculate_risk_measures(
            self,
            input_df: pd.DataFrame
    ) -> pd.DataFrame:
        UCI = -rk.UCI_Abs(input_df) * np.sqrt(self.ret_obs_per_year)  # * 100
        CDaR = -rk.CDaR_Abs(input_df, self.alpha)  # * 100
        EDaR = -rk.EDaR_Abs(input_df, self.alpha)[0]  # * 100
        CVaR = -rk.CVaR_Hist(input_df, self.alpha)  # * 100
        EVaR = -rk.EVaR_Hist(input_df, self.alpha)[0]  # * 100
        Semi = -rk.SemiDeviation(self.get_log_rets(input_df)) * np.sqrt(self.ret_obs_per_year)  # * 100
        df_ret = pd.DataFrame(columns=input_df.columns)
        df_ret.loc['ann_UCI', :] = UCI
        df_ret.loc[f'CVaR_{self.freq}', :] = CVaR
        df_ret.loc[f'EVaR_{self.freq}', :] = EVaR
        df_ret.loc[f'CDaR_{self.freq}', :] = CDaR
        df_ret.loc[f'EDaR_{self.freq}', :] = EDaR
        df_ret.loc['ann_Semi', :] = Semi
        return df_ret

    def get_expost_retperf_col(
            self,
            input_df: pd.DataFrame,
            dd_details: bool = False,
            bench_sharpe: float = 1
    ) -> pd.DataFrame:
        """
        """
        input_df = input_df.copy()
        assert isinstance(input_df, pd.Series) or isinstance(input_df, pd.DataFrame), "input should be a pd.Series or pd.DataFrame"
        if isinstance(input_df, pd.Series):
            input_df = input_df.to_frame()
        assert input_df.shape[1] == 1, "only one return stream is computed in thos function"
        df_sr = self.calculate_sharpe_ratio(input_df, type='geometric', log_rets=self.log_rets)
        df_sr.loc[:, 'N'] = len(input_df)
        if (df_sr.loc[:, 'N'] < 10).any():
            tmp = df_sr.loc[:, ['vol', 'sharpe_ratio']]
            tmp.columns = ['adjusted_vol', 'sharpe_ratio_autocorr_adjusted']
            df_sr.loc[:, ['adjusted_vol', 'sharpe_ratio_autocorr_adjusted']] = tmp
        if self.df_rets_bench is not None:
            # Regression based IR better as ex-ante estimate?
            df_ir = self.get_information_ratio(input_df, log_rets=self.log_rets)
            if self.log_rets:
                drop_cols = ['log_terminal_ret', 'log_ann_returns'],
            else:
                drop_cols = ['terminal_ret', 'ann_returns']
            df_sr = pd.concat([df_sr, df_ir.drop(columns=drop_cols)], axis=1)
        df_sr = df_sr.T
        df_sr = pd.concat([df_sr, self.calculate_risk_measures(input_df)], axis=0)
        if self.rf_rets is not None:
            upi_sort_col = 'excess_ann_returns'
        else:
            upi_sort_col = 'ann_returns'
        df_sr.loc['UPI', :] = df_sr.loc[upi_sort_col, :] / -df_sr.loc['ann_UCI', :]  # *100
        df_sr.loc['Sortino', :] = df_sr.loc[upi_sort_col, :] / -df_sr.loc['ann_Semi', :]  # *100
        df_sr = pd.concat([df_sr, self.calculate_return_skewness(input_df).T], axis=0)
        df_sr = pd.concat([df_sr, self.calculate_return_kurtosis(input_df).T], axis=0)
        if not df_sr.loc['robust_skw', :].isna().any():
            df_sr.loc['MTR', :] = self.minimum_track_record_length(
                df_sr.loc['sharpe_ratio_autocorr_adjusted', :].values[0],
                bench_sharpe,
                skewness_of_returns=df_sr.loc['robust_skw', :].values[0],
                kurtosis_of_returns=df_sr.loc['robust_kurt', :].values[
                    0])
            df_sr.loc['PSR', :] = self.probabilistic_sharpe_ratio(
                df_sr.loc['sharpe_ratio_autocorr_adjusted', :].values[0],
                bench_sharpe, df_sr.loc['N', :].values[0],
                skewness_of_returns=df_sr.loc['robust_skw', :].values[0],
                kurtosis_of_returns=df_sr.loc['robust_kurt', :].values[
                    0])
        else:
            df_sr.loc['MTR', :] = np.nan
            df_sr.loc['PSR', :] = np.nan

        ####
        # returns based:
        # skew, kurtosis etc.
        # serenity ratio, pitfall indicator, ulcer

        # accuracy based
        # tail ratio
        # common sense ratio
        # win rate,
        # Outlier Win Ratio: 99th Percentile of Returns / Mean Positive Return
        # Outlier Loss Ratio: 1st Percentile of Returns / Mean Negative Return
        # payoff ratio en payoff factor, om convexity te meten

        # penalized sharpe
        # average daily etc. ATR andere technical indicators die helpen
        # alpha beta, benchmark?



        if dd_details:
            dd_dets = input_df.dropna().add(1).cumprod().vbt(freq=self.dd_freq).drawdowns.stats().to_frame() \
                .drop(['Start Index', 'End Index'])#.astype('float')
            cols =['Coverage [%]', 'Total Records', 'Total Recovered Drawdowns',
                   'Total Active Drawdowns', 'Active Drawdown [%]', 'Active Recovery [%]', 'Active Recovery Return [%]',
                   'Max Drawdown [%]', 'Avg Drawdown [%]', 'Max Recovery Return [%]', 'Avg Recovery Return [%]']
            dd_dets.loc[cols, :] = dd_dets.loc[cols, :].astype('float')
            dd_dets.columns = df_sr.columns
            df_sr = pd.concat([df_sr, dd_dets], axis=0)
            df_sr.loc['Max Drawdown [%]', :] = df_sr.loc['Max Drawdown [%]', :].values[0] / 100
            df_sr.loc['Calmar', :] = df_sr.loc[upi_sort_col, :] / df_sr.loc['Max Drawdown [%]', :]  # *100
        if self.rounding is not None:
            df_sr = df_sr.astype('float').round(self.rounding)
        df_sr.loc['Start', :] = input_df.index[0].strftime('%Y-%m-%d')
        df_sr.loc['End', :] = input_df.index[-1].strftime('%Y-%m-%d')
        return df_sr
    # het idee is dat jeiets bouwt wat je kutn rollen of niet
    # je maakt een rolling functie die alles rollt, daarvoor gebruitk ie of de volle ret_perfs
    # of hij gebruitk de rolling functies van
    # daarnaast kun je toevoegen ATR, en andere ratios die vbt geeft, parkinson? gebruik vbt indicators hiervoor
    # je kut ook de indicator factory gebruiken hiervoor
    # check returns en generic accessors
    # up down capture

    def get_rolling_expost_retperf(
            self,
            dd_details: bool = True,
            rolling_window: int = None,
            dropna: bool = True
    ) -> dict:
        if dropna:
            df_rets_use = self.df_rets.copy().dropna()
        else:
            raise NotImplementedError
        # ipdb.set_trace()
        pbar = tqdm(df_rets_use.columns, total=len(df_rets_use.columns), desc='Calculating rolling performance')
        perf_cols = ['Ann. Ret.', 'Ann. Vol', 'SR', 'IR', 'UCI', 'UPI']
        df_res = {}
        df_res['Ann. Ret.'] = pd.DataFrame()
        df_res['Ann. Vol'] = pd.DataFrame()
        df_res['SR'] = pd.DataFrame()
        df_res['IR'] = pd.DataFrame()
        df_res['UCI'] = pd.DataFrame()
        df_res['UPI'] = pd.DataFrame()
        for col in pbar:
            df_res_col = []
            pbar2 = tqdm(df_rets_use[[col]].dropna().rolling(rolling_window),
                         total=df_rets_use[[col]].shape[0], desc='rolling the window, slow, fix this')
            for df_window in pbar2:
                if df_window.shape[0] >= rolling_window:
                    tmp = self.get_expost_retperf_col(df_window, dd_details=dd_details).T
                    tmp.index = [pd.to_datetime(tmp['End'].values[0])]
                    tmp = tmp[['ann_returns', 'adjusted_vol', 'sharpe_ratio_autocorr_adjusted',
                            'IR_autocorr_adjusted', 'ann_UCI', 'UPI']]
                    tmp.columns = perf_cols
                    df_res_col.append(tmp)
            concat_tmp = pd.concat(df_res_col)
            df_res['Ann. Ret.'][col] = concat_tmp['Ann. Ret.']
            df_res['Ann. Vol'][col] = concat_tmp['Ann. Vol']
            df_res['SR'][col] = concat_tmp['SR']
            df_res['IR'][col] = concat_tmp['IR']
            df_res['UCI'][col] = concat_tmp['UCI']
            df_res['UPI'][col] = concat_tmp['UPI']
        return df_res

    @property
    def default_perf_dict(self) -> dict:
        ex_post_perf_dict = {
            'Start': 'Start', 'End': 'End', 'terminal_ret': 'Terminal Ret.',
            'ann_returns': 'Ann. Ret.',
            'excess_ann_returns': 'Excess Ann. Ret.', 'adjusted_vol': 'Ann. Vol',
            'sharpe_ratio_autocorr_adjusted': 'SR',
            'active_returns': 'Active Ret.', 'adjusted_TE': 'TE', 'IR_autocorr_adjusted': 'IR',
            'ann_Semi': 'Semi Dev.', 'Sortino': 'Sortino',
            'robust_skw': 'Skew', 'robust_kurt': 'Kurt', 'MTR': 'MTR',
            'Max Drawdown [%]': 'Max DD', 'Calmar': 'Calmar', 'ann_UCI': 'UCI', 'UPI': 'UPI',
            f'EDaR_{self.freq}': f'EDaR_{self.freq}'
        }
        return ex_post_perf_dict

    def get_expost_retperf(
            self,
            expost_perf_dict: dict = None,
            dd_details: bool = True,
            windows: List[int] = None
    ) -> pd.DataFrame:
        if expost_perf_dict is None:
            expost_perf_dict = self.default_perf_dict

        df_out = []
        for col in self.df_rets.columns:
            tmp = self.get_expost_retperf_col(
                self.df_rets[[col]].dropna(),
                dd_details=dd_details
            )
            if windows is not None:
                tmp_windows = []
                for window in windows:
                    tmp_window = self.get_expost_retperf_col(
                        self.df_rets[[col]].dropna().tail(window),
                        dd_details=dd_details
                    )
                    tmp_window.index = tmp.index + ' ' + str(window) + self.freq
                    tmp_windows.append(tmp_window)
                tmp = pd.concat([tmp] + tmp_windows, axis=0)
            df_out.append(tmp)
        df_out = pd.concat(df_out, axis=1)
        df_out = self.clean_performance(df_out, expost_perf_dict, windows=windows)
        self.expost_retperf = df_out
        return self.expost_retperf

    # def get_expost_retperf_rolling(
    #         self,
    #         expost_perf_dict: dict,
    #         dd_details: bool = False,
    # ) -> pd.DataFrame:
    #     rolling sharpe
    #     rolling IR
    #     rolling ret
    #

    def clean_performance(
            self,
            ex_post_perfs: pd.DataFrame,
            ex_post_perf_dict: dict,
            windows: List[int] = None
    ):
        inds = list(ex_post_perf_dict.keys())
        values = list(ex_post_perf_dict.values())
        out = [] + inds
        vals_out = [] + values
        if windows is not None:
            for window in windows:
                rem = 'End' + ' ' + str(window) + self.freq
                tmp = [i + ' ' + str(window) + self.freq for i in inds]
                vals_tmp = [i + ' ' + str(window) + self.freq for i in values]
                tmp.remove(rem)
                vals_tmp.remove(rem)
                out = out + tmp
                vals_out = vals_out + vals_tmp
        ex_post_perfs = ex_post_perfs.loc[out, :]
        ex_post_perfs.index = vals_out
        new_col_names = []
        for name in values:
            cols = [i for i in ex_post_perfs.index if name in i]
            cols = pd.DataFrame(cols).drop_duplicates().values.flatten().tolist()
            add_cols = []
            for i in cols:
                duplicate_test = [k == i for k in new_col_names]
                if not any(duplicate_test):
                    add_cols.append(i)
            new_col_names = new_col_names + add_cols
        ex_post_perfs = ex_post_perfs.loc[new_col_names, :]
        return ex_post_perfs


    @staticmethod
    def prep_man_signs(
            df_input: pd.DataFrame,
            cm_bench: str,
            cm_predict: str,
            drop_orig: bool = True
    ) -> pd.DataFrame:
        df_in = np.sign(df_input[[cm_bench, cm_predict]])
        df_in[cm_predict + cm_bench] = df_in[cm_predict]
        if not df_in[(df_in[cm_bench] == 0)].empty:
            raise Exception(
                "still need to program the case where the benchmark has returns that are neither positive or negative")
        df_in.loc[(df_in[cm_predict] < 0) & (df_in[cm_bench] < 0), cm_predict + cm_bench] = 100
        df_in.loc[(df_in[cm_predict] > 0) & (df_in[cm_bench] < 0), cm_predict + cm_bench] = -1
        df_in.loc[(df_in[cm_predict] < 0) & (df_in[cm_bench] < 0), cm_predict + cm_bench] = 1
        if drop_orig:
            df_in = df_in.drop(cm_predict, axis=1)
        return df_in

    @staticmethod
    def get_acc_metrics(
            df_in: pd.DataFrame,
            cm_benchs: Union[list, str],
            cm_predict: str,
            metric_list: list = None,
            ret_cm: bool = True,
            graph_cm: bool = False,
            print_imbalance: bool = False,
            from_rets: bool = True

    ) -> Tuple[list, dict]:
        list_acc = []
        cm_dict = {}
        if isinstance(cm_benchs, str):
            cm_benchs = [cm_benchs]
        for cm_bench in cm_benchs:
            if from_rets:
                ipdb.set_trace()
                # df_accuracy = SignalEval().prep_man_signs(df_in, cm_bench, cm_predict)
            else:
                df_accuracy = df_in[[cm_bench, cm_predict]]
                df_accuracy.columns = [cm_bench, cm_predict + cm_bench]
            cm = ConfusionMatrix(df_accuracy[cm_bench].to_numpy(), df_accuracy[cm_predict + cm_bench].to_numpy(),
                                 digit=5)
            if ret_cm == True:
                cm_dict[cm_predict + cm_bench] = cm
            if print_imbalance:
                print(cm_bench, " imbalance is ", str(cm.imbalance))
            if graph_cm:
                raise Exception("graphing of confusion matrices while building them is not implemented yet")
            class_metrics = pd.DataFrame(cm.class_stat)
            overall_metrics = pd.DataFrame(cm.overall_stat)
            if metric_list is None:
                metric_list = cm.recommended_list
            class_metrics = class_metrics[class_metrics.columns[class_metrics.columns.isin(metric_list)]]
            overall_metrics = overall_metrics[overall_metrics.columns[overall_metrics.columns.isin(metric_list)]]
            df_metrics = pd.concat([class_metrics, overall_metrics], axis=1)
            df_metrics.columns = df_metrics.columns + '_' + cm_bench
            list_acc.append(df_metrics)
        return list_acc, cm_dict

    # def get_expost_acc(
    #         self,
    #         expost_perf_dict: dict,
    #         dd_details: bool = False,
    #         windows: List[int] = None,
    # ) -> pd.DataFrame:
    #     if self.expost_retperf is None:
    #         df_out = []
    #         for col in self.df_rets.columns:
    #             tmp = self.get_expost_retperf_col(
    #                 self.df_rets[[col]].dropna(),
    #                 dd_details=dd_details
    #             )
    #             if windows is not None:
    #                 tmp_windows = []
    #                 for window in windows:
    #                     tmp_window = self.get_expost_retperf_col(
    #                         self.df_rets[[col]].dropna().tail(window),
    #                         dd_details=dd_details
    #                     )
    #                     tmp_window.index = tmp.index + ' ' + str(window) + self.freq
    #                     tmp_windows.append(tmp_window)
    #                 tmp = pd.concat([tmp] + tmp_windows, axis=0)
    #             df_out.append(tmp)
    #         df_out = pd.concat(df_out, axis=1)
    #         df_out = self.clean_performance(df_out, expost_perf_dict, windows=windows)
    #         self.expost_retperf = df_out
    #         return self.expost_retperf
    #     else:
    #         return self.expost_retperf



    def purged_resample_perfs(
            self,
            df_in: pd.DataFrame,
            cm_predict: str,
            cm_benchs: Union[list, str],
            ret_obs_per_year: int = None,
            dd_freq: str = None,
            purged_resample_pars: dict = None,
            ret_pars: dict = None,
            acc_pars: dict = None
    ) -> tuple:
        # ipdb.set_trace()
        if purged_resample_pars is None and self.purged_resample_pars is None:
            raise Exception("purged_resample_pars not given, please input in either ")
        if ret_pars is None and self.ret_pars is None:
            raise Exception("ret_pars not given, please input in either ")
        if acc_pars is None and self.acc_pars is None:
            raise Exception("acc_pars not given, please input in either ")
        if purged_resample_pars is not None:
            self.purged_resample_pars = purged_resample_pars
        if ret_pars is not None:
            self.ret_pars = ret_pars
        if acc_pars is not None:
            self.acc_pars = acc_pars
        if ret_obs_per_year is not None:
            self.ret_obs_per_year = ret_obs_per_year
        if dd_freq is not None:
            self.dd_freq = dd_freq

        # sample_pars
        testing_horizon_data = self.purged_resample_pars['testing_horizon_data']
        holdout = self.purged_resample_pars['holdout']  # 3*12
        n_splits_comb = self.purged_resample_pars['n_splits_comb']
        n_test_splits_comb = self.purged_resample_pars['n_test_splits_comb']
        frequency_string_data = self.purged_resample_pars['frequency_string_data']
        embargo_percentage = self.purged_resample_pars['embargo_percentage']
        split_diagnostics = self.purged_resample_pars['split_diagnostics']
        extend_out_series = self.purged_resample_pars['split_diagnostics']

        # acc_pars
        metric_list = self.acc_pars['metric_list']
        ret_cm = self.acc_pars['ret_cm']
        graph_cm = self.acc_pars['graph_cm']
        print_imbalance = self.acc_pars['print_imbalance']

        # ret_pars
        benchmark = self.ret_pars['benchmark']
        calc_excess_ret = self.ret_pars['calc_excess_ret']
        alpha = self.ret_pars['alpha']
        rounding = self.ret_pars['rounding']
        dd_details = self.ret_pars['dd_details']

        embargo_td = determine_embargo(df_in, embargo_percentage)
        print(compute_splits_paths(n_splits_comb, n_test_splits_comb))
        splits_list, rets_use, _ = purged_comb_splits(df_in.dropna(), testing_horizon_data,
                                                      frequency_string_data, n_splits_comb, n_test_splits_comb,
                                                      holdout=holdout,
                                                      embargo_td=embargo_td, extend_out_series=extend_out_series,
                                                      diagnostics=split_diagnostics)

        train_series_un, test_series_un, test_series_un, ret_res, acc_res, cm_res = [], [], [], [], [], []
        rets_use.index.name = 'date'
        for i, indices in enumerate(tqdm(splits_list, total=len(splits_list))):
            train_set, test_set = indices[0:2]
            train_df = rets_use.iloc[train_set]
            test_df = rets_use.iloc[test_set]
            if len(train_df.index) > 40:  # 60
                #         print(train_df.iloc[0].name, train_df.iloc[-1].name, len(train_df.index) )
                #         print(test_df.iloc[0].name, test_df.iloc[-1].name, len(test_df.index) )
                train_stitched = stitch_subsamples(train_df)
                test_stitched = stitch_subsamples(test_df)
                train_series_un.append(train_stitched)
                test_series_un.append(test_stitched)
                for col in train_stitched:
                    ipdb.set_trace()
                    # ret_res.append(
                #         SignalEval().calculate_all_retperfs(train_stitched[[col]],
                #                                             ret_obs_per_year=self.ret_obs_per_year, benchmark=benchmark,
                #                                             calc_excess_ret=calc_excess_ret, alpha=alpha,
                #                                             rounding=rounding, dd_details=dd_details, dd_freq=self.dd_freq))
                # list_acc, dict_cm = SignalEval().get_acc_metrics(train_stitched, cm_benchs, cm_predict,
                #                                                  metric_list=metric_list, ret_cm=ret_cm,
                #                                                  graph_cm=graph_cm, print_imbalance=print_imbalance)
                # acc_res.append(pd.concat(list_acc, axis=1))
                # cm_res.append(dict_cm)
        return pd.concat(ret_res, axis=1), pd.concat(acc_res), cm_res

# def plot_all_performance(wrets_df, rets_per_year, def_bm_sr, rounding, print_sample, rolling_sharpe_window,
#                          plot_all=True, compute_rolling=True, legend=False):
#     results_list = []
#
#     ############################################################
#     sh_table3 = reteval.calculate_prob_sharpe_multi(wrets_df, rets_per_year,
#                                                     def_bm_sr, rounding, window=rets_per_year * 3,
#                                                     print_sample=print_sample)
#     results_list.append(sh_table3)
#     if plot_all:
#         fig, ax = plt.subplots(5, 4, figsize=(40, 25))
#         wrets_df.add(1).cumprod().plot(ax =  ax.flatten()[0])
#         ax.flatten()[1].table(cellText=sh_table3.values, rowLabels=sh_table3.index,
#                               colLabels=sh_table3.columns, loc='center')
#         ax.flatten()[1].axis("off")
#         ax.flatten()[1].set_title("Return stats past 3 Yr", fontsize=16, y=1.25, pad=-10)
#
#     ############################################################
#     sh_table5 = reteval.calculate_prob_sharpe_multi(wrets_df, rets_per_year,
#                                                     def_bm_sr, rounding, window=rets_per_year * 5,
#                                                     print_sample=print_sample)
#     results_list.append(sh_table5)
#     if plot_all:
#         ax.flatten()[2].table(cellText=sh_table5.values, rowLabels=sh_table5.index,
#                               colLabels=sh_table5.columns, loc='center')
#         ax.flatten()[2].axis("off")
#         ax.flatten()[2].set_title("Return stats past 5 Yr", fontsize=16, y=1.25, pad=-10)
#     ############################################################
#     sh_table10 = reteval.calculate_prob_sharpe_multi(wrets_df, rets_per_year,
#                                                      def_bm_sr, rounding, window=rets_per_year * 10,
#                                                      print_sample=print_sample)
#     results_list.append(sh_table10)
#     if plot_all:
#         ax.flatten()[3].table(cellText=sh_table10.values, rowLabels=sh_table10.index,
#                               colLabels=sh_table10.columns, loc='center')
#         ax.flatten()[3].axis("off")
#         ax.flatten()[3].set_title("Return stats past 10 Yr", fontsize=16, y=1.25, pad=-10)
#     ############################################################
#     sh_tablefull = reteval.calculate_prob_sharpe_multi(wrets_df, rets_per_year,
#                                                        def_bm_sr, rounding,
#                                                        print_sample=print_sample)
#     results_list.append(sh_tablefull)
#     if plot_all:
#         ax.flatten()[4].table(cellText=sh_tablefull.values, rowLabels=sh_tablefull.index,
#                               colLabels=sh_tablefull.columns, loc='center')
#         ax.flatten()[4].axis("off")
#         ax.flatten()[4].set_title("Return stats full history", fontsize=16, y=1.25, pad=-10)
#
#     if compute_rolling:
#         rolling_stats_list = []
#         for i, col in enumerate(wrets_df):
#             rolling_temp = reteval.compute_rolling_stats(wrets_df[col].dropna(), rolling_sharpe_window, rets_per_year,
#                                                          def_bm_sr, rounding)
#             rolling_stats_list.append(rolling_temp)
#         results_list.append(rolling_stats_list)
#         if plot_all:
#             for stats in rolling_stats_list:
#                 stats['annualized_returns'].plot(ax=ax.flatten()[5], title='ann. returns', legend=legend)
#                 stats['adjusted_vol'].plot(ax=ax.flatten()[6], title='adj. vol', legend=legend)
#                 stats['sharpe_ratio_autocorr_adjusted'].plot(ax=ax.flatten()[7], title='adj. SR', legend=legend)
#                 stats['psr_robust'].plot(ax=ax.flatten()[8], title='psr')
#                 stats['terminal_wealth'].plot(ax=ax.flatten()[9], title='terminal wealth', legend=legend)
#                 stats['robust_skw'].plot(ax=ax.flatten()[10], title='skew', legend=legend)
#                 stats['robust_kurt'].plot(ax=ax.flatten()[11], title='kurt', legend=legend)
#                 stats['UCI'].plot(ax=ax.flatten()[12], title='UCI', legend=legend)
#                 stats['ADD'].plot(ax=ax.flatten()[13], title='ADD', legend=legend)
#                 stats['EDaR'].plot(ax=ax.flatten()[14], title='EDaR', legend=legend)
#                 stats['MDD'].plot(ax=ax.flatten()[15], title='MDD', legend=legend)
#                 stats['UPI'].plot(ax=ax.flatten()[16], title='UPI', legend=legend)
#
#     fig = plt.gcf()
#     fig.tight_layout()
#     return results_list

class PredictionPerformance:
    sig_level = 0.05
    rounding = 4
    acc_metric_list = ['F1', 'BM', 'MCC', 'CEN', 'MCEN', 'DP']

    def __init__(
            self,
            df_pred: pd.DataFrame,
            df_true: pd.DataFrame,
            df_rf_rets: pd.DataFrame,
            freq: str,
    ) -> None:
        assert isinstance(freq, str), 'freq should be a string'
        assert isinstance(df_pred, pd.DataFrame), 'df_pred should be a dataframe'
        assert isinstance(df_true, pd.DataFrame), 'df_true should be a dataframe'
        # assert (df_pred.columns == df_true.columns).all(), 'df_pred and df_true should have the same columns'
        assert (df_pred.index == df_true.index).all(), 'df_pred and df_true should have the same index'
        assert df_true.shape[1] == 1, 'df_true should have only 1 column'
        assert df_pred.shape[1] == 1, 'df_pred should have only 1 column'
        self.df_pred = df_pred.copy()
        self.df_true = df_true.copy()
        self.freq = freq
        self.perf_obj = SignalEval(
            df_rets=df_pred,
            df_rets_bench=df_true,
            freq=freq,
            alpha=self.sig_level,
            rounding=self.rounding,
            df_rf_rets=df_rf_rets
        )
        self._ex_post_perf_dict = None
        self.df_ret_perfs = None
        self.df_acc_perfs = None
        self.df_pred_perfs = None

    @property
    def ex_post_perf_dict(
            self
    ):
        if self._ex_post_perf_dict is None:
            ex_post_perf_dict = {
                'Start': 'Start', 'End': 'End', 'N': 'N', 'terminal_ret': 'Terminal Ret.',
                'ann_returns': 'Ann. Ret.', 'vol': 'Ann. Vol.',
                'adjusted_vol': 'Ann. Vol. adj.', 'sharpe_ratio_autocorr_adjusted': 'SR',
                f'ann_returns_{self.df_true.columns[0]}': f"Ann. Ret. {self.df_true.columns[0]}",
                'active_returns': 'Active Ret.', 'TE': 'TE',
                'adjusted_TE': 'TE adj.', 'IR_autocorr_adjusted': 'IR',
                'comp_active_returns': 'Comp Act Return',
                'ann_Semi': 'Semi Dev.', 'Sortino': 'Sortino',
                'robust_skw': 'Skew', 'robust_kurt': 'Kurt', 'MTR': 'MTR',
                'Max Drawdown [%]': 'Max DD', 'Calmar': 'Calmar', 'ann_UCI': 'UCI', 'UPI': 'UPI',
                f'EVaR_{self.freq}': f'EVaR_{self.freq}',
                f'EDaR_{self.freq}': f'EDaR_{self.freq}'}
            return ex_post_perf_dict
        else:
            return self._ex_post_perf_dict

    def get_ret_perf(
            self
    ) -> Self:
        df_perfs = self.perf_obj.get_expost_retperf(
            self.ex_post_perf_dict,
            dd_details=True,
            windows=None
        )
        df_perfs = df_perfs.T
        df_perfs['name'] = df_perfs.index[0]
        assert df_perfs.index.shape[0] == 1, 'ret_perf for one prediction series only'
        df_perfs.index = [self.df_pred.index[-1]]
        self.df_ret_perfs = df_perfs
        return self

    def get_acc_perf(
            self
    ) -> Self:
        df_acc = np.sign(self.df_true.join(self.df_pred))
        df_res = self.perf_obj.get_acc_metrics(
            df_acc,
            cm_benchs=self.df_true.columns[0],
            cm_predict=self.df_pred.columns[0],
            metric_list=self.acc_metric_list,
            print_imbalance=True,
            from_rets=False
        )
        df_res = df_res[0][0]
        df_out = []
        for col in df_res.columns:
            tmp = df_res[[col]]
            tmp = tmp.T
            assert tmp.index.shape[0] == 1, 'tmp should have only 1 row'
            tmp.columns = tmp.columns.astype(str) + tmp.index[0]
            tmp.index = [self.df_pred.index[-1]]
            df_out.append(tmp)
        df_out = pd.concat(df_out, axis=1)
        self.df_acc_perfs = df_out
        return self

    def get_pred_perf(
            self
    ) -> Self:
        r2 = r2_score(self.df_true, self.df_pred)
        mse = mean_squared_error(self.df_true, self.df_pred)
        df_true_norm = (self.df_true - self.df_true.min()) / (self.df_true.max() - self.df_true.min())
        df_pred_norm = (self.df_pred - self.df_pred.min()) / (self.df_pred.max() - self.df_pred.min())
        msle = mean_squared_log_error(df_true_norm, df_pred_norm)
        mape = mean_absolute_percentage_error(self.df_true, self.df_pred)
        mae = median_absolute_error(self.df_true, self.df_pred)
        max = max_error(self.df_true, self.df_pred)
        df_out = pd.DataFrame(
            {'r2': r2, 'mse': mse, 'msle': msle, 'mape': mape, 'mae': mae, 'max': max},
            index=[self.df_pred.index[-1]]
        )
        self.df_pred_perfs = df_out
        return self

