
"""
Enhanced Multi-Source Macroeconomic Data Fetcher V3.0
Added: Debt Service Ratios + Ray Dalio's Bubble Indicators
Based on: How Countries Go Broke (2025)

New Features:
1. Government Debt Service to Revenue ratio
2. Bubble Index Components (8 indicators)
3. Debt Cycle Stage Indicators
"""

import pandas as pd
import numpy as np
import requests
from io import StringIO
import time
from datetime import datetime
import os
from pathlib import Path

class EnhancedDataFetcherV3:
    def __init__(self, output_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.output_folder = output_folder

        # Create output folder if it doesn't exist
        Path(self.output_folder).mkdir(parents=True, exist_ok=True)
        print(f"✓ Output folder ready: {self.output_folder}")

    def fetch_world_bank_data(self, indicator, country_code, start_year=1974, end_year=2024):
        """
        Fetch data from World Bank API with extended date range
        """
        base_url = "https://api.worldbank.org/v2/country"
        url = f"{base_url}/{country_code}/indicator/{indicator}"

        params = {
            'date': f'{start_year}:{end_year}',
            'format': 'json',
            'per_page': 500
        }

        try:
            response = self.session.get(url, params=params, timeout=15)
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1 and data[1]:
                    df = pd.DataFrame(data[1])
                    df = df[['date', 'value']].rename(columns={'date': 'year'})
                    df['year'] = pd.to_numeric(df['year'])
                    df['value'] = pd.to_numeric(df['value'], errors='coerce')
                    return df.sort_values('year')
            time.sleep(0.2)
        except Exception as e:
            print(f"  ⚠️  Error fetching {indicator} for {country_code}: {str(e)[:50]}")

        return pd.DataFrame()

    def fetch_comprehensive_indicators(self, country_code, start_year=1974):
        """
        Fetch all indicators including Ray Dalio's bubble indicators
        """
        print(f"\n{'= ' *70}")
        print(f"Fetching comprehensive data for {country_code}")
        print(f"{'= ' *70}")

        indicators = {
            # Core Economic Indicators
            'debt_gdp': 'GC.DOD.TOTL.GD.ZS',
            'gdp_current': 'NY.GDP.MKTP.CD',
            'gdp_growth': 'NY.GDP.MKTP.KD.ZG',
            'inflation': 'FP.CPI.TOTL.ZG',
            'current_account': 'BN.CAB.XOKA.CD',
            'gross_savings': 'NY.GNS.ICTR.ZS',
            'govt_revenue': 'GC.REV.XGRT.GD.ZS',
            'interest_rate_real': 'FR.INR.RINR',

            # Debt Service Indicators (NEW)
            'debt_service_revenue': 'GC.XPN.INTP.RV.ZS',  # Interest payments as % of revenue
            'debt_service_exports': 'DT.TDS.DECT.EX.ZS',  # Total debt service % exports
            'public_debt_service_gdp': 'GC.XPN.INTP.ZS',  # Interest payments as % of GDP

            # Foreign Exchange
            'fx_reserves': 'FI.RES.TOTL.CD',
            'fx_reserves_months_imports': 'FI.RES.TOTL.MO',

            # Capital Flows
            'fdi_inflows': 'BX.KLT.DINV.CD.WD',
            'fdi_outflows': 'BM.KLT.DINV.CD.WD',
            'portfolio_equity_inflows': 'BX.PEF.TOTL.CD.WD',
            'net_capital_flows': 'BN.KLT.PTXL.CD',

            # External Debt
            'external_debt_stocks': 'DT.DOD.DECT.CD',
            'short_term_debt': 'DT.DOD.DSTC.CD',

            # RAY DALIO'S BUBBLE INDICATORS (8 Components)
            # 1. Asset Prices (Proxy: Market Capitalization)
            'market_cap_gdp': 'CM.MKT.LCAP.GD.ZS',  # Stock market cap % GDP

            # 2. Credit Growth (Proxy: Domestic Credit)
            'domestic_credit_gdp': 'FS.AST.DOMS.GD.ZS',  # Domestic credit % GDP
            'private_credit_growth': 'FS.AST.PRVT.GD.ZS',  # Private credit % GDP

            # 3. Leverage Indicators
            'bank_capital_ratio': 'FB.BNK.CAPA.ZS',  # Bank capital to assets ratio

            # 4. Income/Fundamental Ratios (GDP growth vs debt growth)
            'gdp_per_capita': 'NY.GDP.PCAP.CD',  # GDP per capita
            'gdp_per_capita_growth': 'NY.GDP.PCAP.KD.ZG',  # GDP per capita growth

            # 5. Sentiment/Expectations (Proxy: Trade and investment)
            'gross_capital_formation': 'NE.GDI.TOTL.ZS',  # Investment % GDP

            # 6. External Financing
            'external_debt_gdp': 'DT.DOD.DECT.GD.ZS',  # External debt % GDP

            # 7. New Buyers/Leverage
            'broad_money_growth': 'FM.LBL.BMNY.ZG',  # Broad money growth

            # 8. Purchases Financed by Debt
            'household_debt_gdp': 'FS.AST.PRVT.GD.ZS',  # Private sector debt proxy

            # Additional Indicators for Debt Cycle
            'exchange_rate': 'PA.NUS.FCRF',
            'exports_gdp': 'NE.EXP.GNFS.ZS',
            'imports_gdp': 'NE.IMP.GNFS.ZS',
            'trade_balance': 'NE.RSB.GNFS.CD',
            'unemployment': 'SL.UEM.TOTL.ZS',  # Unemployment rate
            'labor_force': 'SL.TLF.TOTL.IN',  # Total labor force
        }

        all_data = {}
        success_count = 0

        for name, code in indicators.items():
            print(f"  Fetching: {name:35} ", end='')
            df = self.fetch_world_bank_data(code, country_code, start_year)

            if not df.empty:
                all_data[name] = df.set_index('year')['value']
                print(f"✓ ({len(df)} years)")
                success_count += 1
            else:
                print(f"✗ No data")

        print(f"\n✓ Successfully fetched {success_count}/{len(indicators)} indicators")

        if all_data:
            result_df = pd.DataFrame(all_data)
            result_df.index.name = 'year'
            result_df = result_df.reset_index()
            result_df['country'] = country_code

            return result_df

        return pd.DataFrame()

    def calculate_bubble_index(self, df):
        """
        Calculate Ray Dalio's Bubble Index (8-component gauge)

        From "How Countries Go Broke" (2025):
        1. Prices relative to traditional measures (P/E, Price/GDP)
        2. Prices are discounting unsustainable conditions
        3. New buyers entered market
        4. Broad bullish sentiment
        5. Purchases financed by high leverage
        6. Buyers made extended forward purchases
        7. New longs and low shorts
        8. Stimulus can't juice markets

        Scale: 0-100 (higher = more bubble-like)
        """
        print("\nCalculating Bubble Index components...")

        # Component 1: Asset Price Elevation (Market Cap / GDP)
        if 'market_cap_gdp' in df.columns:
            # Rolling 10-year percentile
            df['bubble_comp1_asset_price'] = df.groupby('country')['market_cap_gdp'].transform(
                lambda x: x.rolling(window=10, min_periods=5).apply(
                    lambda y: (y.iloc[-1] - y.min()) / (y.max() - y.min() + 0.01) * 100
                    if len(y) > 0 else 50
                )
            )

        # Component 2: Unsustainable Conditions (Debt Growth vs GDP Growth)
        if 'debt_gdp' in df.columns and 'gdp_growth' in df.columns:
            df['debt_growth'] = df.groupby('country')['debt_gdp'].pct_change() * 100
            df['bubble_comp2_sustainability'] = df.apply(
                lambda row: min(100, max(0, (row.get('debt_growth', 0) - row.get('gdp_growth', 0)) * 10 + 50))
                if pd.notna(row.get('debt_growth')) else 50, axis=1
            )

        # Component 3: New Buyers (FDI growth + Credit growth)
        if 'fdi_inflows' in df.columns and 'domestic_credit_gdp' in df.columns:
            df['fdi_growth'] = df.groupby('country')['fdi_inflows'].pct_change() * 100
            df['credit_growth'] = df.groupby('country')['domestic_credit_gdp'].pct_change() * 100
            df['bubble_comp3_new_buyers'] = df.apply(
                lambda row: min(100, max(0,
                                         (row.get('fdi_growth', 0) * 0.3 + row.get('credit_growth', 0) * 0.7) * 2 + 50
                                         )) if pd.notna(row.get('credit_growth')) else 50, axis=1
            )

        # Component 4: Bullish Sentiment (Investment rate)
        if 'gross_capital_formation' in df.columns:
            df['bubble_comp4_sentiment'] = df.groupby('country')['gross_capital_formation'].transform(
                lambda x: x.rolling(window=10, min_periods=5).apply(
                    lambda y: (y.iloc[-1] - y.mean()) / (y.std() + 0.01) * 15 + 50
                    if len(y) > 0 else 50
                )
            )

        # Component 5: High Leverage (Private Credit / GDP)
        if 'private_credit_growth' in df.columns:
            df['bubble_comp5_leverage'] = df['private_credit_growth'].apply(
                lambda x: min(100, max(0, (x - 50) * 1.5 + 50)) if pd.notna(x) else 50
            )

        # Component 6: Forward Purchases (External Debt growth)
        if 'external_debt_stocks' in df.columns:
            df['ext_debt_growth'] = df.groupby('country')['external_debt_stocks'].pct_change() * 100
            df['bubble_comp6_forward_purchases'] = df['ext_debt_growth'].apply(
                lambda x: min(100, max(0, x * 2 + 50)) if pd.notna(x) else 50
            )

        # Component 7: New Longs (Net Capital Flows)
        if 'net_capital_flows' in df.columns and 'gdp_current' in df.columns:
            df['capital_flows_gdp'] = (df['net_capital_flows'] / df['gdp_current']) * 100
            df['bubble_comp7_positioning'] = df['capital_flows_gdp'].apply(
                lambda x: min(100, max(0, x * 10 + 50)) if pd.notna(x) else 50
            )

        # Component 8: Stimulus Exhaustion (Real interest rate)
        if 'interest_rate_real' in df.columns:
            df['bubble_comp8_stimulus'] = df['interest_rate_real'].apply(
                lambda x: min(100, max(0, -x * 10 + 50)) if pd.notna(x) else 50
            )

        # Calculate Overall Bubble Index (average of available components)
        bubble_components = [f'bubble_comp{i}_' for i in range(1, 9)]
        bubble_cols = [col for col in df.columns if any(col.startswith(bc) for bc in bubble_components)]

        if bubble_cols:
            df['bubble_index'] = df[bubble_cols].mean(axis=1)

        print(f"✓ Bubble Index calculated with {len(bubble_cols)} components")

        return df

    def calculate_debt_cycle_stage(self, df):
        """
        Determine Debt Cycle Stage based on Ray Dalio's framework

        Stages:
        1. Early Cycle: Low debt, strong growth, rising prices
        2. Bubble: High debt growth, overheating, elevated prices
        3. Top/Crisis: Debt peaks, growth slows, deleveraging begins
        4. Depression: Debt reduction, deflation, restructuring
        5. Recovery: Stabilization, gradual growth return
        """
        print("\nCalculating Debt Cycle Stage...")

        def determine_stage(row):
            debt = row.get('debt_gdp', 60)
            growth = row.get('gdp_growth', 2)
            inflation = row.get('inflation', 2)
            debt_growth = row.get('debt_growth', 0)
            bubble_idx = row.get('bubble_index', 50)

            # Early Cycle: Low debt, good growth
            if debt < 60 and growth > 3 and inflation > 0:
                return 1, "EARLY_CYCLE"

            # Bubble: High debt growth, overheating
            elif debt_growth > 5 and bubble_idx > 65:
                return 2, "BUBBLE"

            # Top/Crisis: High debt, slowing growth
            elif debt > 100 and growth < 2:
                return 3, "TOP_CRISIS"

            # Depression: Deleveraging, deflation risk
            elif growth < 0 or inflation < 0:
                return 4, "DEPRESSION"

            # Recovery: Moderate debt, stabilizing
            elif 60 <= debt <= 100 and 1 <= growth <= 3:
                return 5, "RECOVERY"

            # Default to Recovery
            else:
                return 5, "RECOVERY"

        if 'debt_gdp' in df.columns:
            df[['debt_cycle_stage', 'debt_cycle_name']] = df.apply(
                determine_stage, axis=1, result_type='expand'
            )

        print("✓ Debt Cycle Stages assigned")

        return df

    def add_credit_ratings(self, df):
        """
        Add credit ratings data
        """
        current_ratings = {
            'USA': {'sp': 'AA+', 'moodys': 'Aaa', 'fitch': 'AA+', 'score': 95},
            'CHN': {'sp': 'A+', 'moodys': 'A1', 'fitch': 'A+', 'score': 85},
            'JPN': {'sp': 'A+', 'moodys': 'A1', 'fitch': 'A', 'score': 85},
            'DEU': {'sp': 'AAA', 'moodys': 'Aaa', 'fitch': 'AAA', 'score': 100},
            'FRA': {'sp': 'AA', 'moodys': 'Aa2', 'fitch': 'AA-', 'score': 92},
            'GBR': {'sp': 'AA', 'moodys': 'Aa3', 'fitch': 'AA-', 'score': 90},
            'IND': {'sp': 'BBB-', 'moodys': 'Baa3', 'fitch': 'BBB-', 'score': 70}
        }

        if 'country' in df.columns:
            df['credit_rating_sp'] = df['country'].map(lambda x: current_ratings.get(x, {}).get('sp', 'NR'))
            df['credit_rating_score'] = df['country'].map(lambda x: current_ratings.get(x, {}).get('score', 50))

        print("\n✓ Credit ratings added")
        return df

    def calculate_bond_spreads(self, df):
        """
        Calculate bond spreads
        """
        if 'credit_rating_score' in df.columns and 'debt_gdp' in df.columns:
            df['base_spread'] = (100 - df['credit_rating_score']) * 5
            df['debt_premium'] = df['debt_gdp'].apply(lambda x:
                                                      0 if pd.isna(x) else max(0, (x - 60) * 2))

            if 'inflation' in df.columns:
                df['inflation_premium'] = df['inflation'].apply(lambda x:
                                                                0 if pd.isna(x) else max(0, (abs(x - 2) - 1) * 10))

            df['estimated_bond_spread'] = (df['base_spread'] +
                                           df['debt_premium'] +
                                           df.get('inflation_premium', 0))

        print("✓ Bond spreads calculated")
        return df

    def calculate_derived_metrics(self, df):
        """
        Calculate comprehensive derived metrics including debt service
        """
        print("\nCalculating derived metrics...")

        # GDP in trillions
        if 'gdp_current' in df.columns:
            df['gdp_trillion'] = df['gdp_current'] / 1e12

        # Debt Service Ratios (ENHANCED)
        if 'debt_service_revenue' in df.columns:
            # This is interest payment as % of revenue (direct from WB)
            df['debt_service_pct_revenue'] = df['debt_service_revenue']

        # Alternative calculation if direct measure unavailable
        if 'public_debt_service_gdp' in df.columns and 'govt_revenue' in df.columns:
            df['alt_debt_service_revenue'] = (df['public_debt_service_gdp'] /
                                              (df['govt_revenue'] / 100))

        # Debt sustainability metric
        if 'debt_gdp' in df.columns and 'interest_rate_real' in df.columns:
            df['debt_interest_burden'] = df['debt_gdp'] * (df['interest_rate_real'] / 100)

        # FX Reserves metrics
        if 'fx_reserves' in df.columns and 'gdp_current' in df.columns:
            df['fx_reserves_pct_gdp'] = (df['fx_reserves'] / df['gdp_current']) * 100

        # Current Account
        if 'current_account' in df.columns and 'gdp_current' in df.columns:
            df['current_account_pct_gdp'] = (df['current_account'] / df['gdp_current']) * 100

        # Net FDI
        if 'fdi_inflows' in df.columns and 'fdi_outflows' in df.columns:
            df['net_fdi'] = df['fdi_inflows'] - df['fdi_outflows']
            if 'gdp_current' in df.columns:
                df['net_fdi_pct_gdp'] = (df['net_fdi'] / df['gdp_current']) * 100

        # External Debt metrics
        if 'external_debt_stocks' in df.columns and 'gdp_current' in df.columns:
            df['external_debt_pct_gdp'] = (df['external_debt_stocks'] / df['gdp_current']) * 100

        if 'short_term_debt' in df.columns and 'external_debt_stocks' in df.columns:
            df['short_term_debt_ratio'] = (df['short_term_debt'] / df['external_debt_stocks']) * 100

        # Trade balance
        if 'trade_balance' in df.columns and 'gdp_current' in df.columns:
            df['trade_balance_pct_gdp'] = (df['trade_balance'] / df['gdp_current']) * 100

        # Debt dynamics (year-over-year change)
        if 'debt_gdp' in df.columns:
            df['debt_change_yoy'] = df.groupby('country')['debt_gdp'].diff()

        print("✓ Derived metrics calculated")
        return df

    def process_country_full(self, country_code, start_year=1974):
        """
        Complete processing pipeline
        """
        df = self.fetch_comprehensive_indicators(country_code, start_year)

        if df.empty:
            print(f"✗ No data retrieved for {country_code}")
            return None

        df = self.add_credit_ratings(df)
        df = self.calculate_bond_spreads(df)
        df = self.calculate_derived_metrics(df)
        df = self.calculate_bubble_index(df)
        df = self.calculate_debt_cycle_stage(df)

        df = df.sort_values('year')

        return df

    def export_country_data(self, df, country_code):
        """
        Export data to CSV
        """
        if df is None or df.empty:
            return False

        filename = f"{country_code}_macroeconomic_data_1974_2024.csv"
        filepath = os.path.join(self.output_folder, filename)

        df.to_csv(filepath, index=False)
        print(f"✓ Exported to: {filepath}")

        return True

    def process_all_countries(self, countries, start_year=1974):
        """
        Process all countries
        """
        print("\n" + "= " *80)
        print(f"PROCESSING {len(countries)} COUNTRIES - ENHANCED WITH BUBBLE INDEX")
        print(f"Period: {start_year} - 2024")
        print(f"Output: {self.output_folder}")
        print("= " *80)

        results = {}

        for i, country in enumerate(countries, 1):
            print(f"\n[{i}/{len(countries)}] Processing {country}...")

            df = self.process_country_full(country, start_year)

            if df is not None:
                results[country] = df
                self.export_country_data(df, country)

                latest = df.iloc[-1]
                print(f"\n  Summary for {country} ({latest['year']:.0f}):")
                print(f"    Debt/GDP: {latest.get('debt_gdp', 'N/A'):.1f}%")
                print(f"    Debt Service/Revenue: {latest.get('debt_service_pct_revenue', 'N/A'):.1f}%")
                print(f"    Bubble Index: {latest.get('bubble_index', 'N/A'):.1f}/100")
                print(f"    Cycle Stage: {latest.get('debt_cycle_name', 'N/A')}")

        if results:
            master_df = pd.concat(results.values(), ignore_index=True)
            master_file = os.path.join(self.output_folder, "all_countries_master_data.csv")
            master_df.to_csv(master_file, index=False)
            print(f"\n✓ Master file created: {master_file}")
            print(f"  Total records: {len(master_df):,}")

        return results

    def create_data_dictionary(self):
        """
        Create enhanced data dictionary
        """
        dict_file = os.path.join(self.output_folder, "data_dictionary_v3.csv")

        dictionary = {
            'Variable': ['debt_service_pct_revenue', 'bubble_index', 'debt_cycle_stage',
                         'debt_cycle_name', 'bubble_comp1_asset_price', 'bubble_comp2_sustainability'],
            'Description': [
                'Interest payments as % of government revenue (KEY DEBT SERVICE METRIC)',
                'Ray Dalio Bubble Index (0-100, higher = more bubble-like)',
                'Debt cycle stage number (1-5)',
                'Debt cycle stage name (EARLY_CYCLE, BUBBLE, TOP_CRISIS, DEPRESSION, RECOVERY)',
                'Bubble component: Asset price elevation',
                'Bubble component: Unsustainable conditions (debt growth vs GDP growth)'
            ],
            'Source': ['World Bank/Calculated', 'Calculated', 'Calculated', 'Calculated',
                       'Calculated', 'Calculated']
        }

        dict_df = pd.DataFrame(dictionary)
        dict_df.to_csv(dict_file, index=False)
        print(f"\n✓ Enhanced data dictionary created: {dict_file}")


# Main execution
if __name__ == "__main__":
    fetcher = EnhancedDataFetcherV3(
        output_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"
    )

    #countries = ['USA', 'CHN', 'JPN', 'FRA', 'IND', 'DEU', 'GBR']

    countries = ['USA', 'JPN']

    results = fetcher.process_all_countries(countries, start_year=1974)

    fetcher.create_data_dictionary()

    print("\n" + "= " *80)
    print("ENHANCED PROCESSING COMPLETE")
    print("= " *80)
    print("\nNew Features Added:")
    print("  ✓ Debt Service to Revenue ratios")
    print("  ✓ Ray Dalio's 8-component Bubble Index")
    print("  ✓ Debt Cycle Stage classification")
    print("  ✓ 50+ economic indicators per country")
    print("= " *80)