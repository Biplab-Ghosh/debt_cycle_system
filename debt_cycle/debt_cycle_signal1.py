
"""
Debt Cycle Investment Signal Generator
Based on Ray Dalio's Framework from:
- How Countries Go Broke (2025)
- Big Debt Cycle (2018)

Generates investment signals based on debt sustainability metrics

 Debt Cycle Investment Signal Generator

Calculates Debt Sustainability Score (0-100) based on Dalio's framework
Generates Investment Signals: STRONG BUY, BUY, HOLD, SELL, STRONG SELL
Creates comprehensive dashboards with 6 key charts
Comparative analysis across countries
Weighted scoring system considering:

Debt/GDP ratio (25%)
Growth dynamics (25%)
External balance (20%)
Savings rate (15%)
Inflation (15%)


"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class DebtCycleAnalyzer:
    def __init__(self, data_df):
        """
        Initialize with macro data DataFrame
        """
        self.df = data_df
        self.signals = {}

    def calculate_debt_sustainability_score(self, country_data):
        """
        Calculate comprehensive debt sustainability score (0-100)
        Lower score = higher risk

        Based on Dalio's framework indicators:
        1. Debt/GDP ratio
        2. Debt growth rate vs GDP growth rate
        3. Interest payment burden
        4. External balance (current account)
        5. Savings rate
        """
        scores = {}

        # 1. Debt/GDP Score (weight: 25%)
        debt_gdp = country_data.get('debt_gdp', np.nan)
        if pd.notna(debt_gdp):
            if debt_gdp < 60:
                scores['debt_level'] = 100
            elif debt_gdp < 90:
                scores['debt_level'] = 80
            elif debt_gdp < 120:
                scores['debt_level'] = 60
            elif debt_gdp < 150:
                scores['debt_level'] = 40
            else:
                scores['debt_level'] = 20

        # 2. Growth vs Debt Dynamic (weight: 25%)
        gdp_growth = country_data.get('gdp_growth', np.nan)
        if pd.notna(gdp_growth) and pd.notna(debt_gdp):
            # Simplified: Can the economy grow out of debt?
            if gdp_growth > 3:
                scores['growth_dynamic'] = 100
            elif gdp_growth > 2:
                scores['growth_dynamic'] = 80
            elif gdp_growth > 1:
                scores['growth_dynamic'] = 60
            elif gdp_growth > 0:
                scores['growth_dynamic'] = 40
            else:
                scores['growth_dynamic'] = 20

        # 3. External Balance (weight: 20%)
        current_account = country_data.get('current_account', np.nan)
        gdp_current = country_data.get('gdp_current', np.nan)

        if pd.notna(current_account) and pd.notna(gdp_current) and gdp_current != 0:
            ca_pct_gdp = (current_account / gdp_current) * 100
            if ca_pct_gdp > 2:
                scores['external_balance'] = 100
            elif ca_pct_gdp > 0:
                scores['external_balance'] = 80
            elif ca_pct_gdp > -3:
                scores['external_balance'] = 60
            elif ca_pct_gdp > -5:
                scores['external_balance'] = 40
            else:
                scores['external_balance'] = 20

        # 4. Savings Rate (weight: 15%)
        savings = country_data.get('gross_savings', np.nan)
        if pd.notna(savings):
            if savings > 30:
                scores['savings'] = 100
            elif savings > 20:
                scores['savings'] = 80
            elif savings > 15:
                scores['savings'] = 60
            elif savings > 10:
                scores['savings'] = 40
            else:
                scores['savings'] = 20

        # 5. Inflation (weight: 15%)
        inflation = country_data.get('inflation', np.nan)
        if pd.notna(inflation):
            if 1.5 <= inflation <= 3:
                scores['inflation'] = 100  # Goldilocks zone
            elif 0 <= inflation < 1.5 or 3 < inflation <= 5:
                scores['inflation'] = 70
            elif inflation < 0 or 5 < inflation <= 10:
                scores['inflation'] = 40
            else:
                scores['inflation'] = 10  # High inflation or deep deflation

        # Calculate weighted average
        weights = {
            'debt_level': 0.25,
            'growth_dynamic': 0.25,
            'external_balance': 0.20,
            'savings': 0.15,
            'inflation': 0.15
        }

        total_score = 0
        total_weight = 0

        for component, weight in weights.items():
            if component in scores:
                total_score += scores[component] * weight
                total_weight += weight

        if total_weight > 0:
            final_score = total_score / total_weight
        else:
            final_score = np.nan

        return final_score, scores

    def generate_investment_signal(self, sustainability_score):
        """
        Generate investment signal based on debt sustainability

        Signal categories:
        - STRONG BUY (80-100): Strong fundamentals
        - BUY (60-80): Good fundamentals
        - HOLD (40-60): Neutral
        - SELL (20-40): Warning signs
        - STRONG SELL (0-20): Critical risk
        """
        if pd.isna(sustainability_score):
            return "INSUFFICIENT DATA", "gray"

        if sustainability_score >= 80:
            return "STRONG BUY", "darkgreen"
        elif sustainability_score >= 60:
            return "BUY", "green"
        elif sustainability_score >= 40:
            return "HOLD", "orange"
        elif sustainability_score >= 20:
            return "SELL", "red"
        else:
            return "STRONG SELL", "darkred"

    def analyze_all_countries(self):
        """
        Analyze all countries in the dataset
        """
        results = []

        # Get latest year data for each country
        latest_year = self.df['year'].max()
        latest_data = self.df[self.df['year'] == latest_year]

        print(f"\nDEBT CYCLE ANALYSIS - {latest_year}")
        print("= " *100)
        print \
            (f"{'Country':<10} {'Score':<8} {'Signal':<15} {'Debt/GDP':<12} {'Growth':<10} {'CA/GDP':<10} {'Savings':<10}")
        print("- " *100)

        for _, country_row in latest_data.iterrows():
            country = country_row['country']

            # Calculate sustainability score
            score, components = self.calculate_debt_sustainability_score(country_row)

            # Generate signal
            signal, color = self.generate_investment_signal(score)

            # Extract key metrics
            debt_gdp = country_row.get('debt_gdp', np.nan)
            growth = country_row.get('gdp_growth', np.nan)
            ca_gdp = (country_row.get('current_account', 0) / country_row.get('gdp_current', 1)) * 100 if pd.notna \
                (country_row.get('gdp_current')) else np.nan
            savings = country_row.get('gross_savings', np.nan)

            print \
                (f"{country:<10} {score:>6.1f}   {signal:<15} {debt_gdp:>10.1f}%  {growth:>8.1f}%  {ca_gdp:>8.1f}%  {savings:>8.1f}%")

            results.append({
                'country': country,
                'year': latest_year,
                'sustainability_score': score,
                'signal': signal,
                'debt_gdp': debt_gdp,
                'gdp_growth': growth,
                'current_account_gdp': ca_gdp,
                'gross_savings': savings,
                'component_scores': components
            })

        print("= " *100)

        return pd.DataFrame(results)

    def plot_debt_cycle_dashboard(self, country):
        """
        Create comprehensive dashboard for a country
        """
        country_data = self.df[self.df['country'] == country].sort_values('year')

        if country_data.empty:
            print(f"No data available for {country}")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Debt Cycle Dashboard - {country}', fontsize=16, fontweight='bold')

        # 1. Debt/GDP over time
        ax1 = axes[0, 0]
        ax1.plot(country_data['year'], country_data['debt_gdp'], marker='o', linewidth=2)
        ax1.axhline(y=60, color='green', linestyle='--', label='Low Risk')
        ax1.axhline(y=90, color='orange', linestyle='--', label='Medium Risk')
        ax1.axhline(y=120, color='red', linestyle='--', label='High Risk')
        ax1.set_title('Government Debt as % of GDP')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Debt/GDP (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. GDP Growth
        ax2 = axes[0, 1]
        ax2.bar(country_data['year'], country_data['gdp_growth'], color='steelblue')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_title('Real GDP Growth Rate')
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Growth Rate (%)')
        ax2.grid(True, alpha=0.3)

        # 3. Current Account Balance
        ax3 = axes[0, 2]
        ca_pct = (country_data['current_account'] / country_data['gdp_current']) * 100
        colors = ['green' if x > 0 else 'red' for x in ca_pct]
        ax3.bar(country_data['year'], ca_pct, color=colors)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_title('Current Account as % of GDP')
        ax3.set_xlabel('Year')
        ax3.set_ylabel('CA/GDP (%)')
        ax3.grid(True, alpha=0.3)

        # 4. Inflation Rate
        ax4 = axes[1, 0]
        ax4.plot(country_data['year'], country_data['inflation'], marker='o', color='coral', linewidth=2)
        ax4.axhspan(1.5, 3.0, alpha=0.2, color='green', label='Target Zone')
        ax4.set_title('Inflation Rate (CPI)')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Inflation (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Gross Savings
        ax5 = axes[1, 1]
        ax5.plot(country_data['year'], country_data['gross_savings'], marker='s', color='purple', linewidth=2)
        ax5.set_title('Gross Savings as % of GDP')
        ax5.set_xlabel('Year')
        ax5.set_ylabel('Savings/GDP (%)')
        ax5.grid(True, alpha=0.3)

        # 6. Sustainability Score Trend
        ax6 = axes[1, 2]
        scores = []
        years = []
        for _, row in country_data.iterrows():
            score, _ = self.calculate_debt_sustainability_score(row)
            if pd.notna(score):
                scores.append(score)
                years.append(row['year'])

        if scores:
            ax6.plot(years, scores, marker='o', color='navy', linewidth=2)
            ax6.axhspan(80, 100, alpha=0.2, color='green', label='Strong')
            ax6.axhspan(60, 80, alpha=0.2, color='lightgreen', label='Good')
            ax6.axhspan(40, 60, alpha=0.2, color='yellow', label='Neutral')
            ax6.axhspan(20, 40, alpha=0.2, color='orange', label='Warning')
            ax6.axhspan(0, 20, alpha=0.2, color='red', label='Critical')
            ax6.set_title('Debt Sustainability Score')
            ax6.set_xlabel('Year')
            ax6.set_ylabel('Score (0-100)')
            ax6.set_ylim(0, 100)
            ax6.legend(loc='best', fontsize=8)
            ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{country}_debt_cycle_dashboard.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Dashboard saved as {country}_debt_cycle_dashboard.png")

    def comparative_analysis(self, countries):
        """
        Compare multiple countries side by side
        """
        latest_year = self.df['year'].max()
        latest_data = self.df[self.df['year'] == latest_year]

        comparison = []
        for country in countries:
            country_data = latest_data[latest_data['country'] == country]
            if not country_data.empty:
                row = country_data.iloc[0]
                score, components = self.calculate_debt_sustainability_score(row)
                signal, _ = self.generate_investment_signal(score)

                comparison.append({
                    'Country': country,
                    'Score': score,
                    'Signal': signal,
                    'Debt/GDP': row.get('debt_gdp', np.nan),
                    'Growth': row.get('gdp_growth', np.nan),
                    'Inflation': row.get('inflation', np.nan),
                    'Savings': row.get('gross_savings', np.nan)
                })

        comp_df = pd.DataFrame(comparison)
        comp_df = comp_df.sort_values('Score', ascending=False)

        print("\nCOMPARATIVE ANALYSIS - INVESTMENT RANKING")
        print("= " *80)
        print(comp_df.to_string(index=False))
        print("= " *80)

        return comp_df


# Example usage and testing
if __name__ == "__main__":
    # Create sample data structure (would normally come from data fetcher)
    sample_data = {
        'country': ['USA', 'USA', 'CHN', 'CHN'],
        'year': [2023, 2024, 2023, 2024],
        'debt_gdp': [120.0, 120.79, 85.0, 88.33],
        'gdp_current': [27e12, 29.3e12, 17.5e12, 18.75e12],
        'gdp_growth': [2.5, 2.0, 5.2, 4.8],
        'inflation': [4.0, 2.9, 0.3, 0.2],
        'current_account': [-950e9, -1185.294e9, 380e9, 423.919e9],
        'gross_savings': [18.5, 18.0, 43.5, 43.0]
    }

    df = pd.DataFrame(sample_data)

    # Initialize analyzer
    analyzer = DebtCycleAnalyzer(df)

    # Generate signals
    results = analyzer.analyze_all_countries()

    print("\nINVESTMENT SIGNAL INTERPRETATION:")
    print("= " *80)
    print("STRONG BUY (80-100): Sustainable debt, strong growth, good savings")
    print("BUY (60-80):        Manageable debt, decent growth prospects")
    print("HOLD (40-60):       Neutral risk/reward, watch closely")
    print("SELL (20-40):       Elevated risk, deteriorating fundamentals")
    print("STRONG SELL (0-20): Critical debt crisis risk")
    print("= " *80)

    print("\nNOTE: This system should be used as part of a comprehensive")
    print("investment analysis, not as the sole decision-making tool.")
    print("\nKey factors to monitor:")
    print("- Political stability and institutional quality")
    print("- Currency reserve status (USD, EUR, CNY)")
    print("- External debt vs domestic debt composition")
    print("- Debt maturity profile")
    print("- Central bank independence and monetary policy")