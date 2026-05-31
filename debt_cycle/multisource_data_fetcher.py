
"""
Enhanced Multi-Source Macroeconomic Data Fetcher
Implements fallback mechanisms and multiple data sources

Enhanced Multi-Source Data Fetcher

Implements fallback mechanisms for data reliability
Supports FRED API (for US data - requires free API key)
Bulk fetching for efficiency
Excel export functionality
More robust error handling and rate limiting


"""

import pandas as pd
import numpy as np
import requests
from io import StringIO
import time
from datetime import datetime

class EnhancedDataFetcher:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def fetch_fred_data(self, series_id, api_key=None):
        """
        Fetch data from Federal Reserve Economic Data (FRED)
        Free API key available at: https://fred.stlouisfed.org/docs/api/api_key.html

        Key series for US:
        - GFDEGDQ188S: Federal Debt as % of GDP
        - GDP: Gross Domestic Product
        - FYOINT: Federal Interest Payments
        - FPCPITOTLZGUSA: Inflation rate
        """
        if not api_key:
            print("Note: FRED API requires free API key from https://fred.stlouisfed.org/")
            return pd.DataFrame()

        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            'series_id': series_id,
            'api_key': api_key,
            'file_type': 'json',
            'observation_start': '2000-01-01'
        }

        try:
            response = self.session.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                df = pd.DataFrame(data['observations'])
                df['date'] = pd.to_datetime(df['date'])
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
                return df[['date', 'value']]
        except Exception as e:
            print(f"FRED API error: {e}")

        return pd.DataFrame()

    def fetch_worldbank_bulk(self, country_codes, indicators):
        """
        Fetch multiple indicators for multiple countries efficiently
        """
        all_data = []

        for country in country_codes:
            for ind_name, ind_code in indicators.items():
                try:
                    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{ind_code}"
                    params = {
                        'date': '2000:2024',
                        'format': 'json',
                        'per_page': 100
                    }

                    response = self.session.get(url, params=params, timeout=10)
                    if response.status_code == 200:
                        data = response.json()
                        if len(data) > 1 and data[1]:
                            for obs in data[1]:
                                all_data.append({
                                    'country': country,
                                    'indicator': ind_name,
                                    'year': int(obs['date']),
                                    'value': obs['value']
                                })

                    time.sleep(0.1)  # Rate limiting

                except Exception as e:
                    print(f"Error fetching {ind_name} for {country}: {e}")

        if all_data:
            df = pd.DataFrame(all_data)
            # Pivot to wide format
            df_wide = df.pivot_table(
                index=['country', 'year'],
                columns='indicator',
                values='value'
            ).reset_index()
            return df_wide

        return pd.DataFrame()

    def fetch_oecd_interest_rates(self, country_code):
        """
        Fetch long-term interest rates from OECD
        """
        # OECD countries only
        oecd_countries = ['USA', 'JPN', 'DEU', 'FRA', 'GBR', 'KOR', 'ITA']

        if country_code not in oecd_countries:
            return pd.DataFrame()

        try:
            # OECD data portal API
            url = f"https://stats.oecd.org/SDMX-JSON/data/MEI_FIN/{country_code}.IRLT.A/all"
            response = self.session.get(url, timeout=10)

            if response.status_code == 200:
                print(f"OECD interest rate data available for {country_code}")
                # Parsing SDMX-JSON requires specialized handling

        except Exception as e:
            print(f"OECD API note for {country_code}: {e}")

        return pd.DataFrame()

    def create_comprehensive_dataset(self, countries):
        """
        Create comprehensive dataset from World Bank
        """
        print("\nFetching comprehensive macroeconomic dataset...")
        print("= " *80)

        # Define all indicators
        indicators = {
            'debt_gdp': 'GC.DOD.TOTL.GD.ZS',  # Government debt % GDP
            'gdp_current': 'NY.GDP.MKTP.CD',  # GDP current US$
            'gdp_growth': 'NY.GDP.MKTP.KD.ZG',  # Real GDP growth
            'inflation': 'FP.CPI.TOTL.ZG',  # Inflation
            'current_account': 'BN.CAB.XOKA.CD',  # Current account
            'gross_savings': 'NY.GNS.ICTR.ZS',  # Gross savings % GDP
            'govt_revenue': 'GC.REV.XGRT.GD.ZS',  # Government revenue % GDP
            'interest_rate': 'FR.INR.RINR',  # Real interest rate
        }

        country_map = {
            'USA': 'USA', 'CHN': 'CHN', 'JPN': 'JPN',
            'FRA': 'FRA', 'IND': 'IND', 'DEU': 'DEU', 'GBR': 'GBR'
        }

        wb_codes = [country_map[c] for c in countries if c in country_map]

        df = self.fetch_worldbank_bulk(wb_codes, indicators)

        if not df.empty:
            # Convert GDP to trillions
            if 'gdp_current' in df.columns:
                df['gdp_trillion'] = df['gdp_current'] / 1e12

            # Calculate additional metrics
            df = self.calculate_debt_metrics(df)

            print(f"✓ Fetched data for {df['country'].nunique()} countries")
            print(f"✓ Year range: {df['year'].min():.0f} - {df['year'].max():.0f}")
            print(f"✓ Metrics available: {len([c for c in df.columns if c not in ['country', 'year']])}")

        return df

    def calculate_debt_metrics(self, df):
        """
        Calculate debt sustainability metrics
        """
        # Debt in absolute terms
        if 'debt_gdp' in df.columns and 'gdp_current' in df.columns:
            df['debt_absolute'] = (df['debt_gdp'] / 100) * df['gdp_current']

        # Estimated interest payments (rough approximation)
        if 'debt_absolute' in df.columns and 'interest_rate' in df.columns:
            df['est_interest_payment'] = df['debt_absolute'] * (df['interest_rate'] / 100)

        # Interest as % of revenue
        if 'est_interest_payment' in df.columns and 'govt_revenue' in df.columns and 'gdp_current' in df.columns:
            df['interest_pct_revenue'] = (df['est_interest_payment'] /
                                          ((df['govt_revenue'] / 100) * df['gdp_current'])) * 100

        # Debt service ratio (simplified)
        if 'debt_gdp' in df.columns and 'gdp_growth' in df.columns:
            df['debt_sustainability_ratio'] = df['debt_gdp'] / (df['gdp_growth'] + 1)

        return df

    def verify_against_benchmarks(self, df, benchmarks):
        """
        Comprehensive verification against benchmark values
        """
        print("\n" + "= " *80)
        print("DATA QUALITY VERIFICATION - 2024 BENCHMARKS")
        print("= " *80)

        results = []

        for country, bench_metrics in benchmarks.items():
            country_data = df[(df['country'] == country) & (df['year'] == 2024)]

            if country_data.empty:
                country_data = df[df['country'] == country].iloc[-1:]

            print(f"\n{country}:")
            print("-" * 60)

            for metric, benchmark in bench_metrics.items():
                metric_map = {
                    'debt_gdp': 'debt_gdp',
                    'gdp_trillion': 'gdp_trillion',
                    'gdp_growth': 'gdp_growth',
                    'inflation': 'inflation',
                    'gross_savings': 'gross_savings',
                    'current_account': 'current_account'
                }

                col_name = metric_map.get(metric, metric)

                if col_name in country_data.columns:
                    actual = country_data[col_name].values[0]

                    if pd.notna(actual):
                        # Calculate difference
                        if benchmark != 0:
                            diff_pct = abs(actual - benchmark) / abs(benchmark) * 100
                        else:
                            diff_pct = 0 if actual == 0 else 100

                        # Determine status
                        if diff_pct < 5:
                            status = "✓ EXCELLENT"
                        elif diff_pct < 10:
                            status = "✓ GOOD"
                        elif diff_pct < 20:
                            status = "⚠️  FAIR"
                        else:
                            status = "❌ NEEDS REVIEW"

                        print \
                            (f"  {status:15} {metric:20} Actual: {actual:12.2f}  Benchmark: {benchmark:12.2f}  Diff: {diff_pct:5.1f}%")

                        results.append({
                            'country': country,
                            'metric': metric,
                            'actual': actual,
                            'benchmark': benchmark,
                            'diff_pct': diff_pct,
                            'status': status
                        })
                    else:
                        print(f"  ❌ NO DATA      {metric:20} Data not available")
                else:
                    print(f"  ❌ NOT FOUND    {metric:20} Metric not in dataset")

        return pd.DataFrame(results)

    def export_to_excel(self, df, filename='macro_data_export.xlsx'):
        """
        Export data to Excel with multiple sheets
        """
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Full dataset
            df.to_excel(writer, sheet_name='Full_Data', index=False)

            # Latest year only
            latest_year = df['year'].max()
            df_latest = df[df['year'] == latest_year]
            df_latest.to_excel(writer, sheet_name='Latest_Year', index=False)

            # Country summaries
            for country in df['country'].unique():
                country_df = df[df['country'] == country].sort_values('year')
                country_df.to_excel(writer, sheet_name=f'{country}', index=False)

        print(f"\n✓ Data exported to {filename}")


# Main execution with verification
if __name__ == "__main__":
    fetcher = EnhancedDataFetcher()

    # Define countries
    countries = ['USA', 'CHN', 'JPN', 'FRA', 'IND', 'DEU', 'GBR']

    print("= " *80)
    print("ENHANCED MACROECONOMIC DATA EXTRACTION")
    print("Multi-Source with Quality Verification")
    print("= " *80)

    # Fetch comprehensive dataset
    df = fetcher.create_comprehensive_dataset(countries)

    # Define benchmarks
    benchmarks = {
        'USA': {
            'debt_gdp': 120.79,
            'gdp_trillion': 29.3,
            'gdp_growth': 2.0,
            'inflation': 2.9,
            'gross_savings': 18.0,
            'current_account': -1185.294  # in billions
        },
        'CHN': {
            'debt_gdp': 88.33,
            'gdp_trillion': 18.75,
            'gdp_growth': 4.8,
            'inflation': 0.2,
            'gross_savings': 43.0,
            'current_account': 423.919  # in billions
        }
    }

    # Verify data quality
    verification_results = fetcher.verify_against_benchmarks(df, benchmarks)

    # Display summary statistics
    print("\n" + "= " *80)
    print("DATA SUMMARY BY COUNTRY")
    print("= " *80)

    for country in df['country'].unique():
        country_df = df[df['country'] == country]
        latest = country_df[country_df['year'] == country_df['year'].max()].iloc[0]

        print(f"\n{country} (Latest: {latest['year']:.0f})")
        print(f"  Debt/GDP: {latest.get('debt_gdp', 'N/A')}")
        print(f"  GDP: ${latest.get('gdp_trillion', 'N/A')} trillion")
        print(f"  Growth: {latest.get('gdp_growth', 'N/A')}%")
        print(f"  Inflation: {latest.get('inflation', 'N/A')}%")

    # Export option
    print("\n" + "= " *80)
    print("To export data to Excel, uncomment the following line:")
    print("fetcher.export_to_excel(df, 'macro_investment_data.xlsx')")
    print("= " *80)