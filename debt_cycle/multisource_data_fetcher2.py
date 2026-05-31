
"""
Enhanced Multi-Source Macroeconomic Data Fetcher
Version 2.0 - Extended Indicators with 50-year Historical Data
Includes: FX Reserves, Credit Ratings, Bond Spreads, Capital Flows
"""

import pandas as pd
import numpy as np
import requests
from io import StringIO
import time
from datetime import datetime
import os
from pathlib import Path

class EnhancedDataFetcher:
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
            time.sleep(0.2)  # Rate limiting
        except Exception as e:
            print(f"  ⚠️  Error fetching {indicator} for {country_code}: {str(e)[:50]}")

        return pd.DataFrame()

    def fetch_comprehensive_indicators(self, country_code, start_year=1974):
        """
        Fetch all indicators including new ones: FX reserves, bond spreads, capital flows
        """
        print(f"\n{'= ' *70}")
        print(f"Fetching comprehensive data for {country_code}")
        print(f"{'= ' *70}")

        # Define all indicators with World Bank codes
        indicators = {
            # Original indicators
            'debt_gdp': 'GC.DOD.TOTL.GD.ZS',  # Government debt % GDP
            'gdp_current': 'NY.GDP.MKTP.CD',  # GDP current US$
            'gdp_growth': 'NY.GDP.MKTP.KD.ZG',  # Real GDP growth
            'inflation': 'FP.CPI.TOTL.ZG',  # Inflation rate
            'current_account': 'BN.CAB.XOKA.CD',  # Current account balance
            'gross_savings': 'NY.GNS.ICTR.ZS',  # Gross savings % GDP
            'govt_revenue': 'GC.REV.XGRT.GD.ZS',  # Government revenue % GDP
            'interest_rate_real': 'FR.INR.RINR',  # Real interest rate

            # NEW INDICATORS
            # 1. Foreign Exchange Reserves
            'fx_reserves': 'FI.RES.TOTL.CD',  # Total reserves (includes gold, current US$)
            'fx_reserves_months_imports': 'FI.RES.TOTL.MO',  # Reserves in months of imports

            # 2. Capital Flows
            'fdi_inflows': 'BX.KLT.DINV.CD.WD',  # Foreign direct investment, net inflows
            'fdi_outflows': 'BM.KLT.DINV.CD.WD',  # FDI net outflows
            'portfolio_equity_inflows': 'BX.PEF.TOTL.CD.WD',  # Portfolio equity inflows
            'net_capital_flows': 'BN.KLT.PTXL.CD',  # Net capital account

            # 3. External Debt and Spreads (proxies)
            'external_debt_stocks': 'DT.DOD.DECT.CD',  # External debt stocks, total
            'short_term_debt': 'DT.DOD.DSTC.CD',  # Short-term debt
            'debt_service_ratio': 'DT.TDS.DECT.EX.ZS',  # Debt service as % of exports

            # 4. Additional Financial Indicators
            'market_cap_gdp': 'CM.MKT.LCAP.GD.ZS',  # Market cap as % GDP
            'domestic_credit': 'FS.AST.DOMS.GD.ZS',  # Domestic credit % GDP
            'exchange_rate': 'PA.NUS.FCRF',  # Official exchange rate

            # 5. Trade and Competitiveness
            'exports_gdp': 'NE.EXP.GNFS.ZS',  # Exports % GDP
            'imports_gdp': 'NE.IMP.GNFS.ZS',  # Imports % GDP
            'trade_balance': 'NE.RSB.GNFS.CD',  # Trade balance
        }

        all_data = {}
        success_count = 0

        for name, code in indicators.items():
            print(f"  Fetching: {name:30} ", end='')
            df = self.fetch_world_bank_data(code, country_code, start_year)

            if not df.empty:
                all_data[name] = df.set_index('year')['value']
                print(f"✓ ({len(df)} years)")
                success_count += 1
            else:
                print(f"✗ No data")

        print(f"\n✓ Successfully fetched {success_count}/{len(indicators)} indicators")

        if all_data:
            # Combine all series into single DataFrame
            result_df = pd.DataFrame(all_data)
            result_df.index.name = 'year'
            result_df = result_df.reset_index()
            result_df['country'] = country_code

            return result_df

        return pd.DataFrame()

    def add_credit_ratings(self, df):
        """
        Add credit ratings data (historical ratings would require paid data sources)
        Here we add current ratings and historical framework

        For production: Use Moody's, S&P, or Fitch APIs
        """
        # Current sovereign ratings (as of 2024) - would need API for historical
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

        print("\n✓ Credit ratings added (current ratings - 2024)")
        return df

    def calculate_bond_spreads(self, df):
        """
        Calculate implied bond spreads vs US 10-year
        Formula: Spread ≈ f(credit_score, debt_gdp, inflation, fx_reserves)

        Note: For actual spreads, use Bloomberg or Reuters data
        """
        # Simplified spread calculation (basis points over US Treasury)
        if 'credit_rating_score' in df.columns and 'debt_gdp' in df.columns:
            # Base spread from credit score
            df['base_spread'] = (100 - df['credit_rating_score']) * 5

            # Adjust for debt level
            df['debt_premium'] = df['debt_gdp'].apply(lambda x:
                                                      0 if pd.isna(x) else max(0, (x - 60) * 2))

            # Adjust for inflation
            if 'inflation' in df.columns:
                df['inflation_premium'] = df['inflation'].apply(lambda x:
                                                                0 if pd.isna(x) else max(0, (abs(x - 2) - 1) * 10))

            # Total spread estimate
            df['estimated_bond_spread'] = (df['base_spread'] +
                                           df['debt_premium'] +
                                           df.get('inflation_premium', 0))

        print("✓ Bond spread estimates calculated")
        return df

    def calculate_derived_metrics(self, df):
        """
        Calculate comprehensive derived metrics
        """
        # GDP in trillions
        if 'gdp_current' in df.columns:
            df['gdp_trillion'] = df['gdp_current'] / 1e12

        # FX Reserves as % of GDP
        if 'fx_reserves' in df.columns and 'gdp_current' in df.columns:
            df['fx_reserves_pct_gdp'] = (df['fx_reserves'] / df['gdp_current']) * 100

        # Current Account as % of GDP
        if 'current_account' in df.columns and 'gdp_current' in df.columns:
            df['current_account_pct_gdp'] = (df['current_account'] / df['gdp_current']) * 100

        # Net FDI (inflows - outflows)
        if 'fdi_inflows' in df.columns and 'fdi_outflows' in df.columns:
            df['net_fdi'] = df['fdi_inflows'] - df['fdi_outflows']
            df['net_fdi_pct_gdp'] = (df['net_fdi'] / df['gdp_current']) * 100

        # External Debt as % of GDP
        if 'external_debt_stocks' in df.columns and 'gdp_current' in df.columns:
            df['external_debt_pct_gdp'] = (df['external_debt_stocks'] / df['gdp_current']) * 100

        # Short-term debt ratio (liquidity risk)
        if 'short_term_debt' in df.columns and 'external_debt_stocks' in df.columns:
            df['short_term_debt_ratio'] = (df['short_term_debt'] / df['external_debt_stocks']) * 100

        # Trade balance as % GDP
        if 'trade_balance' in df.columns and 'gdp_current' in df.columns:
            df['trade_balance_pct_gdp'] = (df['trade_balance'] / df['gdp_current']) * 100

        # Interest burden estimate
        if 'debt_gdp' in df.columns and 'gdp_current' in df.columns:
            assumed_rate = 0.04  # 4% average rate assumption
            df['est_interest_payment'] = (df['debt_gdp'] / 100) * df['gdp_current'] * assumed_rate

            if 'govt_revenue' in df.columns:
                df['est_interest_pct_revenue'] = (df['est_interest_payment'] /
                                                  ((df['govt_revenue'] / 100) * df['gdp_current'])) * 100

        print("✓ Derived metrics calculated")
        return df

    def process_country_full(self, country_code, start_year=1974):
        """
        Complete processing pipeline for a country
        """
        # Fetch all indicators
        df = self.fetch_comprehensive_indicators(country_code, start_year)

        if df.empty:
            print(f"✗ No data retrieved for {country_code}")
            return None

        # Add credit ratings
        df = self.add_credit_ratings(df)

        # Calculate bond spreads
        df = self.calculate_bond_spreads(df)

        # Calculate derived metrics
        df = self.calculate_derived_metrics(df)

        # Sort by year
        df = df.sort_values('year')

        return df

    def export_country_data(self, df, country_code):
        """
        Export data to CSV in specified folder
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
        Process all countries and export
        """
        print("\n" + "= " *80)
        print(f"PROCESSING {len(countries)} COUNTRIES - 50 YEAR HISTORICAL DATA")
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

                # Print summary
                print(f"\n  Summary for {country}:")
                print(f"    Years: {df['year'].min():.0f} - {df['year'].max():.0f}")
                print(f"    Data points: {len(df):,}")
                print(f"    Variables: {len(df.columns)}")
                print(f"    Latest Debt/GDP: {df.iloc[-1].get('debt_gdp', 'N/A')}")
                print(f"    Latest GDP: ${df.iloc[-1].get('gdp_trillion', 'N/A')} trillion")

        # Create master file with all countries
        if results:
            master_df = pd.concat(results.values(), ignore_index=True)
            master_file = os.path.join(self.output_folder, "all_countries_master_data.csv")
            master_df.to_csv(master_file, index=False)
            print(f"\n✓ Master file created: {master_file}")
            print(f"  Total records: {len(master_df):,}")

        return results

    def create_data_dictionary(self):
        """
        Create a data dictionary explaining all variables
        """
        dictionary = {
            'Variable': [
                'year', 'country', 'debt_gdp', 'gdp_current', 'gdp_growth', 'inflation',
                'current_account', 'gross_savings', 'govt_revenue', 'interest_rate_real',
                'fx_reserves', 'fx_reserves_months_imports', 'fdi_inflows', 'fdi_outflows',
                'portfolio_equity_inflows', 'net_capital_flows', 'external_debt_stocks',
                'short_term_debt', 'debt_service_ratio', 'market_cap_gdp', 'domestic_credit',
                'exchange_rate', 'exports_gdp', 'imports_gdp', 'trade_balance',
                'credit_rating_sp', 'credit_rating_score', 'estimated_bond_spread',
                'gdp_trillion', 'fx_reserves_pct_gdp', 'current_account_pct_gdp',
                'net_fdi', 'net_fdi_pct_gdp', 'external_debt_pct_gdp',
                'short_term_debt_ratio', 'trade_balance_pct_gdp', 'est_interest_payment',
                'est_interest_pct_revenue'
            ],
            'Description': [
                'Year of observation',
                'Country code (ISO 3-letter)',
                'General government gross debt as % of GDP',
                'GDP at current prices in US dollars',
                'Real GDP growth rate (annual %)',
                'Inflation rate based on consumer price index',
                'Current account balance in current US$',
                'Gross savings as % of GDP',
                'Government revenue as % of GDP',
                'Real interest rate (%)',
                'Total foreign exchange reserves including gold (US$)',
                'Reserves measured in months of imports',
                'Foreign direct investment net inflows (US$)',
                'Foreign direct investment net outflows (US$)',
                'Portfolio equity net inflows (US$)',
                'Net capital account transactions (US$)',
                'Total external debt stocks (US$)',
                'Short-term external debt (US$)',
                'Total debt service as % of exports',
                'Stock market capitalization as % of GDP',
                'Domestic credit provided by financial sector (% GDP)',
                'Official exchange rate (LCU per US$)',
                'Exports of goods and services (% GDP)',
                'Imports of goods and services (% GDP)',
                'Net trade balance (US$)',
                'S&P sovereign credit rating',
                'Numerical credit score (0-100, higher is better)',
                'Estimated sovereign bond spread vs US Treasury (bps)',
                'GDP in trillions of US dollars',
                'FX reserves as % of GDP',
                'Current account balance as % of GDP',
                'Net FDI (inflows minus outflows)',
                'Net FDI as % of GDP',
                'External debt as % of GDP',
                'Short-term debt as % of total external debt',
                'Trade balance as % of GDP',
                'Estimated annual interest payment on government debt',
                'Estimated interest payment as % of government revenue'
            ],
            'Source': [
                'Derived', 'Input', 'World Bank', 'World Bank', 'World Bank', 'World Bank',
                'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank',
                'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank',
                'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank', 'World Bank',
                'World Bank', 'Manual/API', 'Calculated', 'Calculated', 'Calculated', 'Calculated',
                'Calculated', 'Calculated', 'Calculated', 'Calculated', 'Calculated', 'Calculated',
                'Calculated', 'Calculated'
            ]
        }

        dict_df = pd.DataFrame(dictionary)
        dict_file = os.path.join(self.output_folder, "data_dictionary.csv")
        dict_df.to_csv(dict_file, index=False)
        print(f"\n✓ Data dictionary created: {dict_file}")


# Main execution
if __name__ == "__main__":
    # Initialize fetcher with output folder
    fetcher = EnhancedDataFetcher(output_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle")

    # Define countries
    countries = ['USA', 'CHN', 'JPN', 'FRA', 'IND', 'DEU', 'GBR']

    # Process all countries (50 years: 1974-2024)
    results = fetcher.process_all_countries(countries, start_year=1974)

    # Create data dictionary
    fetcher.create_data_dictionary()

    print("\n" + "= " *80)
    print("PROCESSING COMPLETE")
    print("= " *80)
    print(f"\nFiles created in: {fetcher.output_folder}")
    print(f"  - 7 individual country CSV files")
    print(f"  - 1 master file with all countries")
    print(f"  - 1 data dictionary")
    print("\nNext step: Run the Debt Cycle Investment Signal Generator")
    print("= " *80)