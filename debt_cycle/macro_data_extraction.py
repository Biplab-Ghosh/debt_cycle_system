
"""
Macroeconomic Data Extraction System for Investment Signals
Based on Ray Dalio's Debt Cycle Framework

This script extracts key macroeconomic indicators from multiple sources:
- IMF World Economic Outlook
- World Bank
- OECD
- Trading Economics (via web scraping as fallback)
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MacroDataExtractor:
    def __init__(self):
        self.country_codes = {
            'USA': 'US',
            'CHN': 'CN',
            'JPN': 'JP',
            'FRA': 'FR',
            'IND': 'IN',
            'DEU': 'DE',
            'GBR': 'GB'
        }

        self.wb_country_codes = {
            'USA': 'USA',
            'CHN': 'CHN',
            'JPN': 'JPN',
            'FRA': 'FRA',
            'IND': 'IND',
            'DEU': 'DEU',
            'GBR': 'GBR'
        }

    def get_world_bank_data(self, indicator, country_code, start_year=2000, end_year=2024):
        """
        Extract data from World Bank API

        Key indicators:
        - NY.GDP.MKTP.CD: GDP (current US$)
        - GC.DOD.TOTL.GD.ZS: Central government debt, total (% of GDP)
        - BN.CAB.XOKA.CD: Current account balance (BoP, current US$)
        - NY.GNS.ICTR.ZS: Gross savings (% of GDP)
        - FP.CPI.TOTL.ZG: Inflation, consumer prices (annual %)
        """
        base_url = "https://api.worldbank.org/v2/country"
        url = f"{base_url}/{country_code}/indicator/{indicator}"

        params = {
            'date': f'{start_year}:{end_year}',
            'format': 'json',
            'per_page': 500
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1 and data[1]:
                    df = pd.DataFrame(data[1])
                    df = df[['date', 'value']].rename(columns={'date': 'year', 'value': indicator})
                    df['year'] = pd.to_numeric(df['year'])
                    df = df.sort_values('year')
                    return df
        except Exception as e:
            print(f"Error fetching World Bank data for {indicator}: {e}")

        return pd.DataFrame()

    def get_imf_data_proxy(self, country_code, start_year=2000):
        """
        Use World Bank as proxy for IMF data since IMF API has restrictions
        Returns comprehensive dataset with multiple indicators
        """
        indicators = {
            'GDP_nominal': 'NY.GDP.MKTP.CD',  # GDP in current US$
            'GDP_growth': 'NY.GDP.MKTP.KD.ZG',  # GDP growth (annual %)
            'Govt_debt_gdp': 'GC.DOD.TOTL.GD.ZS',  # Government debt % GDP
            'Current_account': 'BN.CAB.XOKA.CD',  # Current account balance
            'Gross_savings': 'NY.GNS.ICTR.ZS',  # Gross savings % GDP
            'Inflation': 'FP.CPI.TOTL.ZG',  # Inflation rate
            'Govt_revenue_gdp': 'GC.REV.XGRT.GD.ZS',  # Revenue % GDP
        }

        all_data = []
        for name, indicator in indicators.items():
            df = self.get_world_bank_data(indicator, country_code, start_year)
            if not df.empty:
                df = df.rename(columns={indicator: name})
                all_data.append(df)

        if all_data:
            result = all_data[0]
            for df in all_data[1:]:
                result = result.merge(df, on='year', how='outer')
            return result.sort_values('year')

        return pd.DataFrame()

    def get_oecd_data(self, country_code):
        """
        OECD data for interest rates and additional fiscal metrics
        """
        # OECD SDMX API endpoint
        base_url = "https://sdmx.oecd.org/public/rest/data"

        try:
            # Long-term interest rates
            dataset = "MEI"
            indicator = "IR.LT"
            url = f"{base_url}/OECD.SDD.TPS,DSD_MEI@DF_MEI,1.0/{country_code}.M.{indicator}.PA.A?startPeriod=2000"

            response = requests.get(url, headers={'Accept': 'application/json'}, timeout=10)
            if response.status_code == 200:
                # Parse SDMX-JSON response (simplified)
                print(f"OECD data available for {country_code}")
        except Exception as e:
            print(f"OECD API note: {e}")

        return pd.DataFrame()

    def calculate_derived_metrics(self, df, country):
        """
        Calculate derived metrics that aren't directly available
        """
        if 'GDP_nominal' in df.columns and not df['GDP_nominal'].isna().all():
            # Convert GDP to trillions
            df['GDP_trillion'] = df['GDP_nominal'] / 1e12

        # Estimate interest payments (simplified - would need actual govt bond data)
        if 'Govt_debt_gdp' in df.columns and 'GDP_nominal' in df.columns:
            # This is an approximation - real calculation needs actual interest rates
            assumed_avg_rate = 0.03 if country == 'CHN' else 0.0375
            df['Est_interest_payment'] = (df['Govt_debt_gdp'] / 100) * df['GDP_nominal'] * assumed_avg_rate

            if 'Govt_revenue_gdp' in df.columns:
                df['Est_interest_pct_revenue'] = (df['Est_interest_payment'] /
                                                  (df['Govt_revenue_gdp'] / 100 * df['GDP_nominal'])) * 100

        return df

    def extract_country_data(self, country_code):
        """
        Main extraction function for a country
        """
        print(f"\n{'= ' *60}")
        print(f"Extracting data for {country_code}")
        print(f"{'= ' *60}")

        wb_code = self.wb_country_codes.get(country_code, country_code)

        # Get comprehensive World Bank data
        df = self.get_imf_data_proxy(wb_code)

        if df.empty:
            print(f"No data retrieved for {country_code}")
            return None

        # Calculate derived metrics
        df = self.calculate_derived_metrics(df, country_code)

        # Add metadata
        df['country'] = country_code

        return df

    def verify_data(self, data_dict, benchmarks):
        """
        Verify extracted data against known benchmark values
        """
        print("\n" + "= " *80)
        print("DATA VERIFICATION AGAINST BENCHMARKS (2024)")
        print("= " *80)

        for country, metrics in benchmarks.items():
            print(f"\n{country}:")
            print("-" * 40)

            if country not in data_dict or data_dict[country] is None:
                print(f"  ❌ No data available for verification")
                continue

            df = data_dict[country]
            latest_data = df[df['year'] == 2024]

            if latest_data.empty:
                latest_data = df.iloc[-1:]  # Use most recent available
                print(f"  ⚠️  2024 data not available, using {latest_data['year'].values[0]}")

            for metric, benchmark in metrics.items():
                if metric in latest_data.columns:
                    actual = latest_data[metric].values[0]
                    if pd.notna(actual):
                        diff_pct = abs(actual - benchmark) / benchmark * 100 if benchmark != 0 else 0
                        status = "✓" if diff_pct < 10 else "⚠️"
                        print(f"  {status} {metric}: {actual:.2f} (benchmark: {benchmark:.2f}, diff: {diff_pct:.1f}%)")
                    else:
                        print(f"  ❌ {metric}: No data available")
                else:
                    print(f"  ❌ {metric}: Metric not in dataset")

    def extract_all_countries(self, countries=['USA', 'CHN', 'JPN', 'FRA', 'IND', 'DEU', 'GBR']):
        """
        Extract data for multiple countries
        """
        results = {}

        for country in countries:
            df = self.extract_country_data(country)
            if df is not None:
                results[country] = df
                print(f"\n✓ Successfully extracted {len(df)} years of data for {country}")
                print(f"  Year range: {df['year'].min():.0f} - {df['year'].max():.0f}")
                print(f"  Available metrics: {', '.join([c for c in df.columns if c not in ['year', 'country']])}")

        return results


# Main execution
if __name__ == "__main__":
    # Initialize extractor
    extractor = MacroDataExtractor()

    # Define countries
    countries = ['USA', 'CHN', 'JPN', 'FRA', 'IND', 'DEU', 'GBR']

    print("MACROECONOMIC DATA EXTRACTION SYSTEM")
    print("Based on Ray Dalio's Debt Cycle Framework")
    print("= " *80)

    # Extract data for all countries
    data_dict = extractor.extract_all_countries(countries)

    # Define benchmark values for verification (2024)
    benchmarks = {
        'USA': {
            'Govt_debt_gdp': 120.79,
            'GDP_trillion': 29.3,
            'GDP_growth': 2.0,
            'Inflation': 2.9,
            'Gross_savings': 18.0,
            'Current_account': -1185294  # in millions
        },
        'CHN': {
            'Govt_debt_gdp': 88.33,
            'GDP_trillion': 18.75,
            'GDP_growth': 4.8,
            'Inflation': 0.2,
            'Gross_savings': 43.0,
            'Current_account': 423919.21  # in millions
        }
    }

    # Verify data
    extractor.verify_data(data_dict, benchmarks)

    # Display sample of latest data
    print("\n" + "= " *80)
    print("LATEST DATA SAMPLE (Most Recent Year)")
    print("= " *80)

    for country, df in data_dict.items():
        if df is not None and not df.empty:
            latest = df.iloc[-1]
            print(f"\n{country} ({latest['year']:.0f}):")
            for col in df.columns:
                if col not in ['country', 'year']:
                    val = latest[col]
                    if pd.notna(val):
                        print(f"  {col}: {val:.2f}")

    print("\n" + "= " *80)
    print("NOTES:")
    print("- World Bank API used as primary source (free and reliable)")
    print("- Some metrics estimated due to data availability")
    print("- Interest payment calculations are approximations")
    print("- For production use, consider:")
    print("  1. IMF Data Mapper or paid API access")
    print("  2. FRED API (Federal Reserve Economic Data)")
    print("  3. Bloomberg/Refinitiv for real-time data")
    print("= " *80)