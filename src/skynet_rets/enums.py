from enum import Enum
from typing_extensions import Self
import ipdb

from enum import Enum

class DerivedDataTypeLevel1(Enum):
    """
    define in terms of "form".
    returns, economic data, market data, pricing, sentiment etc. ratios, etc.
    note that these are seperate from the data created by the signals pipeline
    these are atoms that can be part of the signals or part of other derived data
    """
    RETURNS = "RETURNS"
    STOCKDATA = "DIVIDENDS"
    ECONOMIC = "ECONOMIC"
    MARKET = "MARKET"
    SENTIMENT = "SENTIMENT"
    FUNDDATA = "FUNDDATA"

    #TODO:categorize the rest of the data types


    def __str__(self):
        return self.value

class DerivedDataTypeLevel2(Enum):
    """
    define in terms of types deriveddata.
    """
    HARDDATA = "HARDDATA"
    SOFTDATA = "SOFTDATA"
    FXRETS = "FXRETS"
    RFRETS = "RFRETS"
    FUNDRETS = "FUNDRETS"
    FACTORRETS = "FACTORRETS"
    FEATURERETS = "FEATURERETS"
    PEERGROUPRETS = "PEERGROUPRETS"
    MANRETS = "MANRETS"
    ETFHOLDINGS = "ETFHOLDINGS"
    STOCKDIVIDENDS = "STOCKDIVIDENDS"
    STOCKBIDASK = "STOCKBIDASK"
    # TODO:categorize the rest of the data types

    def __str__(self):
        return self.value

class CurrencyType(Enum):
    """
    A list of popular currencies with simplified format.
    """
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    SEK = "SEK"
    JPY = "JPY"
    TWD = "TWD"
    AUD = "AUD"
    HKD = 'HKD'
    CHF = 'CHF'
    CAD = 'CAD'
    NZD = 'NZD'
    SGD = 'SGD'
    ILS = 'ILS'
    NOK = 'NOK'
    DKK = 'DKK'
    THB = 'THB'
    ZAR = 'ZAR'
    KRW = 'KRW'

    def __str__(self) -> str:
        return str(self.value)


class TimeGridType(Enum):
    """
    A list of popular currencies with simplified format.
    """
    VALUE = "VALUE"
    TS = "TS"
    DF = "DF"
    PANEL = "PANEL"


    def __str__(self) -> str:
        return str(self.value)

class FreqType(Enum):
    """
    A list of popular currencies with simplified format.
    """
    D = "D"
    B = "B"
    M = "M"
    W = "W"
    Q = "Q"
    A = "A"


    def __str__(self) -> str:
        return str(self.value)

class BBGExchToCurr(Enum):
    """
    A list of popular currencies with simplified format.
    """
    US = CurrencyType.USD
    JP = CurrencyType.JPY
    HK = CurrencyType.HKD
    SW = CurrencyType.CHF
    LN = CurrencyType.GBP
    FP = CurrencyType.EUR
    SS = CurrencyType.SEK
    CN = CurrencyType.CAD
    SM = CurrencyType.EUR
    GR = CurrencyType.EUR
    BB = CurrencyType.EUR
    FH = CurrencyType.EUR
    PL = CurrencyType.EUR
    ID = CurrencyType.EUR
    LX = CurrencyType.EUR
    NZ = CurrencyType.NZD
    SP = CurrencyType.SGD
    IT = CurrencyType.ILS
    IM = CurrencyType.EUR
    NO = CurrencyType.NOK
    AV = CurrencyType.EUR
    DC = CurrencyType.DKK
    AU = CurrencyType.AUD
    NA = CurrencyType.EUR
    TB = CurrencyType.THB
    SJ = CurrencyType.ZAR
    UN = CurrencyType.USD
    JT = CurrencyType.JPY
    UW = CurrencyType.USD
    AT = CurrencyType.AUD
    CV = CurrencyType.CAD
    GY = CurrencyType.EUR
    CT = CurrencyType.CAD
    SQ = CurrencyType.SGD
    SE = CurrencyType.CHF
    KS = CurrencyType.KRW


    def __str__(self) -> str:
        return str(self.value)
class BBGTickToYfin(Enum):
    NOVOB = "NOVO-B"

    def __str__(self) -> str:
        return str(self.value)

class BBGTickToIbkr(Enum):
    NOVOB = "NOVO.B"

    def __str__(self) -> str:
        return str(self.value)
class BBGExchToYfinCurr(Enum):
    """
    A list of popular currencies with simplified format.
    """
    US = ""
    # JP = CurrencyType.JPY
    # HK = CurrencyType.HKD
    SW = "SW"
    LN = "L"
    # FP = CurrencyType.EUR
    # SS = CurrencyType.SEK
    # CN = CurrencyType.CAD
    # SM = CurrencyType.EUR
    # GR = CurrencyType.EUR
    # BB = CurrencyType.EUR
    # FH = CurrencyType.EUR
    # PL = CurrencyType.EUR
    # ID = CurrencyType.EUR
    # LX = CurrencyType.EUR
    # NZ = CurrencyType.NZD
    # SP = CurrencyType.SGD
    # IT = CurrencyType.ILS
    IM = "MI"
    # NO = CurrencyType.NOK
    # AV = CurrencyType.EUR
    DC = "CO"
    # AU = CurrencyType.AUD
    NA = "AS"
    # TB = CurrencyType.THB
    # SJ = CurrencyType.ZAR
    # UN = CurrencyType.USD
    # JT = CurrencyType.JPY
    # UW = CurrencyType.USD
    # AT = CurrencyType.AUD
    # CV = CurrencyType.CAD
    # GY = CurrencyType.EUR
    # CT = CurrencyType.CAD
    # SQ = CurrencyType.SGD
    # SE = CurrencyType.CHF
    # KS = CurrencyType.KRW


    def __str__(self) -> str:
        return str(self.value)

# class RawStartDates(Enum):
#     """
#
#     """
#
#     def __init__(
#             self,
#     ) -> :
#
#     def __str__(self) -> str:
#         return str(self.value)

class BBGExchToTZ(Enum):
    US = "ET"
    # JP = CurrencyType.JPY
    # HK = CurrencyType.HKD
    SW = "CET"
    LN = "UTC"
    # FP = CurrencyType.EUR
    # SS = CurrencyType.SEK
    # CN = CurrencyType.CAD
    # SM = CurrencyType.EUR
    # GR = CurrencyType.EUR
    # BB = CurrencyType.EUR
    # FH = CurrencyType.EUR
    # PL = CurrencyType.EUR
    # ID = CurrencyType.EUR
    # LX = CurrencyType.EUR
    # NZ = CurrencyType.NZD
    # SP = CurrencyType.SGD
    # IT = CurrencyType.ILS
    IM = "CET"
    # NO = CurrencyType.NOK
    # AV = CurrencyType.EUR
    DC = "CET"
    # AU = CurrencyType.AUD
    NA = "CET"
    # TB = CurrencyType.THB
    # SJ = CurrencyType.ZAR
    # UN = CurrencyType.USD
    # JT = CurrencyType.JPY
    # UW = CurrencyType.USD
    # AT = CurrencyType.AUD
    # CV = CurrencyType.CAD
    # GY = CurrencyType.EUR
    # CT = CurrencyType.CAD
    # SQ = CurrencyType.SGD
    # SE = CurrencyType.CHF
    # KS = CurrencyType.KRW

    def __str__(self) -> str:
        return str(self.value)



class TickerContainer:

    def __init__(
            self,
            ticker: str,
            start_date: str,
            currency: CurrencyType,
            freq: FreqType,
            asset_type: str,
            ann_fees: float = None,
            tx_costs: float = None,
            end_date: str = None,
            holdings_start_date: str = None,
            holdings_end_date: str = None,
            isin: str = None,
            figi: str = None,
            name: str = None,
            custom_fun: str = None,
            data_path: str = None
    ):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.currency = currency
        self.freq = freq
        self.asset_type = asset_type
        self.ann_fees = ann_fees
        self.tx_costs = tx_costs
        self.holdings_start_date = holdings_start_date
        self.holdings_end_date = holdings_end_date
        self.isin = isin
        self.figi = figi
        self.name = name
        self.custom_fun = custom_fun
        self.data_path = data_path

    @classmethod
    def yfin_stocks_from_bbg(
            cls,
            bbg_ticker: str
    ):
        assert bbg_ticker.endswith(' Equity'), f"bbg_ticker {bbg_ticker} does not end with ' Equity', " \
                                               f"must be an equity ticker"
        bbg_ticker = bbg_ticker.replace(' Equity', '')
        bbg_ticker_base = bbg_ticker.split(' ')[0]
        bbg_ticker_exchange = bbg_ticker.split(' ')[1]
        y_fin_ticker = cls.get_yfin_ticker_full(bbg_ticker_base, bbg_ticker_exchange)
        output = cls(y_fin_ticker, '1900', BBGExchToCurr[bbg_ticker_exchange].value, FreqType.B, 'equity')
        return output

    @staticmethod
    def get_yfin_ticker_full(
            bbg_ticker_base: str,
            bbg_ticker_exchange: str
    ) -> str:
        ticker_base = TickerContainer.get_yfin_ticker_base(bbg_ticker_base)
        if bbg_ticker_exchange == 'US':
            return ticker_base
        else:
            ticker_exchange = BBGExchToYfinCurr[bbg_ticker_exchange].value
            return f"{ticker_base}.{ticker_exchange}"


    @staticmethod
    def get_yfin_ticker_base(
            bbg_ticker: str
    ) -> str:
        if bbg_ticker in BBGTickToYfin._member_names_:
            return BBGTickToYfin[bbg_ticker].value
        else:
            return bbg_ticker

    @staticmethod
    def get_ibkr_ticker_base(
            bbg_ticker: str
    ) -> str:
        if bbg_ticker in BBGTickToIbkr._member_names_:
            return BBGTickToIbkr[bbg_ticker].value
        else:
            return bbg_ticker

    @classmethod
    def ibkr_stocks_from_bbg(
            cls,
            bbg_ticker: str
    ):
        assert bbg_ticker.endswith(' Equity'), f"bbg_ticker {bbg_ticker} does not end with ' Equity', " \
                                               f"must be an equity ticker"
        bbg_ticker = bbg_ticker.replace(' Equity', '')
        bbg_ticker_base = bbg_ticker.split(' ')[0]
        bbg_ticker_exchange = bbg_ticker.split(' ')[1]
        y_fin_ticker = cls.get_ibkr_ticker_base(bbg_ticker_base)
        output = cls(y_fin_ticker, '1900', BBGExchToCurr[bbg_ticker_exchange].value, FreqType.B, 'equity')
        return output


class IndexTickers:
    #TODO: make it so that you can access the tickers more easily, and get an overview of all tickers
    #possibly make a classmethod that returns a dict with all tickers
    # or just
    @classmethod
    def get_bbg_ticker(cls, freq: FreqType):
        cls.NTUSD = TickerContainer('M1CXNRTB  Index', '1900', CurrencyType.USD, freq, 'index',
                                    ann_fees=0.0012)
        cls.NASDAQINDEXUSD = TickerContainer('NDX Index', '1900', CurrencyType.USD, freq, 'index')
        cls.SPXEMINIUSD = TickerContainer('ES1 Index', '1999-01-04', CurrencyType.USD, freq, 'index')
        cls.SPXTUSD = TickerContainer('SPXT Index', '1988-01-04', CurrencyType.USD, freq, 'index')
        cls.SPXEWTUSD = TickerContainer('SPXEWTR Index', '1990-01-01', CurrencyType.USD, freq, 'index')

        if freq in [FreqType.M, FreqType.W, FreqType.B]:
            cls.BUINTRUUUSD = TickerContainer('BUINTRUU Index', '2001-01-01', CurrencyType.USD, freq, 'index',
                                              tx_costs=0.00045)
            cls.NASDAQFUTUSD = TickerContainer('NQ1 Index', '2001-01-01', CurrencyType.USD, freq, 'index')
            cls.UST10YIELDUSD = TickerContainer('USGG10YR Index', '1900-01-01', CurrencyType.USD, freq, 'index')
            # cls.M1WOQUUSD = TickerContainer('M1WOQU Index', '1999-01-01', CurrencyType.USD, freq, 'index',
            #                                 ann_fees=0.0012, tx_costs=0.0002, holdings_start_date='2016-04-01')
            cls.M1WOQUUSD = TickerContainer('M1WOQU Index', '1995-01-01', CurrencyType.USD, freq, 'index',
                                            ann_fees=0.0012, tx_costs=0.0002, holdings_start_date='2013-03-01',
                                            holdings_end_date='2024-02-01')
            cls.M1WOMVOLUSD = TickerContainer('M1WOMVOL Index', '1995-01-01', CurrencyType.USD, freq, 'index',
                                            ann_fees=0.0012, tx_costs=0.0002, holdings_start_date='2013-03-01')
            cls.M1WONQUUSD = TickerContainer('M1WONQ Index', '1995-01-01', CurrencyType.USD, freq, 'index',
                                            ann_fees=0.0012, tx_costs=0.0002, holdings_start_date='2013-03-01')
            cls.SPXEMINIUSD = TickerContainer('ES1 Index', '1999-01-04', CurrencyType.USD, freq, 'index')
            if freq == FreqType.W or freq == FreqType.B:
                cls.MSDEWINEUR = TickerContainer('MSDEWIN Index', '2001-01-01', CurrencyType.EUR, freq, 'index',
                                                 ann_fees=0.0012, tx_costs=0.0002)
                cls.M1WOUSD = TickerContainer('M1WO Index', '1999-01-01', CurrencyType.USD, freq, 'index',
                                              ann_fees=0.0012, tx_costs=0.0002)
                cls.GLAGG35UHUSD = TickerContainer('I03451US Index', '2001-01-16', CurrencyType.USD, freq, 'index',
                                                   ann_fees=0.0019)
                cls.GLAGG35HEUR = TickerContainer('H03451EU Index', '2001-01-16', CurrencyType.EUR, freq, 'index',
                                                  ann_fees=0.0019)
                cls.UST710INDEXUSD = TickerContainer('I05750US Index', '2002-11-18', CurrencyType.USD, freq, 'index')
                cls.GOLDLNPMUSD = TickerContainer('GOLDLNPM Index', '1968-04-01', CurrencyType.USD, freq, 'index',
                                                  ann_fees=0.001, tx_costs=0.00029166666)
                cls.UST20INDEXUSD = TickerContainer('I00850US Index', '1997-06-04', CurrencyType.USD, freq, 'index',
                                                  tx_costs=0.00045)
                cls.NTEUR = TickerContainer('M7CXNRTB Index', '2013-12-13', CurrencyType.USD, freq, 'index',
                                                    ann_fees=0.0012)
            else:
                cls.MSDEWINEUR = TickerContainer('MSDEWIN Index', '1900', CurrencyType.EUR, freq, 'index',
                                                 ann_fees=0.0012, tx_costs=0.0002)
                cls.M1WOUSD = TickerContainer('M1WO Index', '1900', CurrencyType.USD, freq, 'index',
                                              ann_fees=0.0012, tx_costs=0.0002)
                cls.GLAGG35UHUSD = TickerContainer('I03451US Index', '1900', CurrencyType.USD, freq, 'index',
                                                   ann_fees=0.0019)
                cls.GLAGG35HEUR = TickerContainer('H03451EU Index', '1900', CurrencyType.EUR, freq, 'index',
                                                  ann_fees=0.0019)
                cls.UST710INDEXUSD = TickerContainer('I05750US Index', '1900', CurrencyType.USD, freq, 'index')
                cls.GOLDLNPMUSD = TickerContainer('GOLDLNPM Index', '1900', CurrencyType.USD, freq, 'index',
                                                  ann_fees=0.001, tx_costs=0.00029166666)
                cls.UST20INDEXUSD = TickerContainer('I00850US Index', '1900', CurrencyType.USD, freq, 'index',
                                                    tx_costs=0.00045)
                cls.NTEUR = TickerContainer('M7CXNRTB Index', '1900', CurrencyType.USD, freq, 'index',
                                            ann_fees=0.0012)
        else:
            raise NotImplementedError(f"freq {freq} not implemented yet")
        return cls

    @classmethod
    def get_yfin_ticker(cls, freq: FreqType):
        cls.NASDAQPXUSD = TickerContainer('^NDX', '1900', CurrencyType.USD, freq, 'index')
        cls.TLTUSD = TickerContainer('TLT', '1900', CurrencyType.USD, freq, 'index')
        cls.GLDUSD = TickerContainer('GLD', '1900', CurrencyType.USD, freq, 'index')

        return cls

    @classmethod
    def get_custom_ticker(cls, freq: FreqType):
        cls.MSCIQUUSD = TickerContainer('msci_qual', '1900', CurrencyType.USD, freq, 'index',
                                        custom_fun='get_msci_qual', data_path='D:/database/QualIndex.xls')
        return cls

    @classmethod
    def set_ticker_types(
            cls,
            freq: FreqType,
            provider: str = 'bbg'
    ):
        if provider == "bbg":
            return cls.get_bbg_ticker(freq)
        elif provider == 'yfin':
            return cls.get_yfin_ticker(freq)
        else:
            raise NotImplementedError(f"provider {provider} not implemented yet")

class EquityTickers:
    @classmethod
    def get_bbg_ticker(cls, freq: FreqType):
        if freq in [FreqType.A, FreqType.M, FreqType.W, FreqType.B]:
            cls.GLDFUNDUSD = TickerContainer('GLD US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                             tx_costs=0.00029166666)
            cls.TLTUSD = TickerContainer('TLT US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                         tx_costs=0.00045)
            cls.BERKSHIREBUSD = TickerContainer('BRK/B US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.SPYUSD = TickerContainer('SPY US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.LQQUSD = TickerContainer('TQQQ US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.QQQUSD = TickerContainer('QQQ US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.SPXULTRAUSD = TickerContainer('SSO US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.SPXULTRAPROUSD = TickerContainer('UPRO US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.NTEUR = TickerContainer('NTWCEAE NA Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.GMOQUAL3 = TickerContainer('GQETX US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.BLUEBOXTECH = TickerContainer('BLBGTSU LX Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.GOOGL = TickerContainer('GOOGL US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.MSFT = TickerContainer('MSFT US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.CADNATIONAL = TickerContainer('CNI US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.CADPACIFIC = TickerContainer('CP US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.VINCIEUR = TickerContainer('DG FP Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.VISA = TickerContainer('V US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.AIRBUS = TickerContainer('EADSF US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.SNP = TickerContainer('SPGI US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.MOODYS = TickerContainer('MCO US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.SAFRAN = TickerContainer('SAFRF US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.CELLNEXEUR = TickerContainer('CLNX SM Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.UNIONPACIFIC = TickerContainer('UNP US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.GETLINKEUR = TickerContainer('GET FP Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.FER = TickerContainer('FER SM Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.AENAEUR = TickerContainer('AENA SM Equity', '1900', CurrencyType.EUR, freq, 'equity')
            cls.TSMCTWD = TickerContainer('2330 TT Equity', '1900', CurrencyType.TWD, freq, 'equity')
            cls.CHARTER = TickerContainer('CHTR US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.ATLANTIAEUR = TickerContainer('ATL IM Equity', '1900', CurrencyType.EUR, freq, 'equity', end_date='2022-12-07')
            cls.BOSTONPROP = TickerContainer('BXP US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.FOX = TickerContainer('FOXA US Equity', '1900', CurrencyType.USD, freq, 'equity')
            cls.AURIZONAUD = TickerContainer('AZJ AU Equity', '1900', CurrencyType.AUD, freq, 'equity')
            cls.MSCIQUAUD = TickerContainer('QUAL AU Equity', '2014-11-14', CurrencyType.AUD, freq, 'equity',
                                            holdings_start_date='2016-09-01')
            cls.ISHMSCIQNUSD = TickerContainer('IWQU LN Equity', '2014-11-01', CurrencyType.USD, freq, 'equity',
                                            holdings_start_date='2016-09-01')
            cls.GMOQUSD = TickerContainer('GQETX US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                          holdings_start_date='2009-07-01')
            cls.GMOETF = TickerContainer('QLTY US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                          holdings_start_date='2023-12-01')
            cls.SPXQUSD = TickerContainer('SPHQ US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                          holdings_start_date='2013-01-01')
            cls.SPXSCQUSD = TickerContainer('XSHQ US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                          holdings_start_date='2017-01-01')
            cls.SPXMCQUSD = TickerContainer('XMHQ US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                          holdings_start_date='2015-08-01')
            if freq == FreqType.W or freq == FreqType.B:
                if freq == FreqType.B:
                    cls.ISHMSCIWOUSD = TickerContainer('URTH US Equity', '2013-11', CurrencyType.USD, freq, 'equity',
                                                       tx_costs=0.0002, holdings_start_date='2013-01-01')
                    cls.ISHULTRASHORTUSD = TickerContainer('ICSH US Equity', '2014-01-22', CurrencyType.USD, freq, 'equity')
                else:
                    cls.ISHMSCIWOUSD = TickerContainer('URTH US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                                       tx_costs=0.0002,  holdings_start_date='2013-01-01')
                    cls.ISHULTRASHORTUSD = TickerContainer('ICSH US Equity', '1900', CurrencyType.USD, freq, 'equity')
            else:
                cls.ISHMSCIWOUSD = TickerContainer('URTH US Equity', '1900', CurrencyType.USD, freq, 'equity',
                                                   tx_costs=0.0002, holdings_start_date='2013-01-01')
                # tx_costs = 0.0002, holdings_start_date = '2013-01-01')
                cls.ISHULTRASHORTUSD = TickerContainer('ICSH US Equity', '1900', CurrencyType.USD, freq, 'equity')
        else:
            raise NotImplementedError(f"freq {freq} not implemented yet")
        return cls

    @classmethod
    def set_ticker_types(
            cls,
            freq: FreqType,
            provider: str = 'bbg'
    ):
        if provider == "bbg":
            return cls.get_bbg_ticker(freq)
        else:
            raise NotImplementedError(f"provider {provider} not implemented yet")


