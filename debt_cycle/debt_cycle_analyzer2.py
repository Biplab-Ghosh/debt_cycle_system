
"""
Debt Cycle Investment Signal Generator - Version 2.0
Enhanced with Extended Indicators and Automated Data Loading
Based on Ray Dalio's Framework

Reads data from CSV files and generates comprehensive investment signals
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class DebtCycleAnalyzerV2:
    def __init__(self, data_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"):
        """
        Initialize with data folder path
        """
        self.data_folder = data_folder
        self.df = None
        self.signals = {}

        # Create output subfolder for results
        self.output_folder = os.path.join(data_folder, "analysis_results")
        Path(self.output_folder).mkdir(parents=True, exist_ok=True)

        print(f"✓ Analyzer initialized")
        print(f"  Data folder: {data_folder}")
        print(f"  Output folder: {self.output_folder}")

    def load_country_data(self, country_code):
        """
        Load data for a specific country from CSV
        """
        filename = f"{country_code}_macroeconomic_data_1974_2024.csv"
        filepath = os.path.join(self.data_folder, filename)

        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            print(f"✓ Loaded {len(df)} years of data for {country_code}")
            return df
        else:
            print(f"✗ File not found: {filepath}")
            return None

    def load_all_countries(self):
        """
        Load master file with all countries
        """
        master_file = os.path.join(self.data_folder, "all_countries_master_data.csv")

        if os.path.exists(master_file):
            self.df = pd.read_csv(master_file)
            print(f"\n✓ Loaded master dataset: {len(self.df):,} records")
            print(f"  Countries: {self.df['country'].nunique()}")
            print(f"  Years: {self.df['year'].min():.0f} - {self.df['year'].max():.0f}")
            return True
        else:
            print(f"✗ Master file not found: {master_file}")
            print("  Please run Enhanced Data Fetcher first")
            return False

    def calculate_enhanced_debt_sustainability_score(self, country_data):
        """
        Enhanced debt sustainability score with new indicators
        Score: 0-100 (higher = more sustainable)

        Components:
        1. Debt Level (20%)
        2. Growth Dynamics (20%)
        3. External Balance (15%)
        4. Savings & Investment (10%)
        5. Inflation Stability (10%)
        6. FX Reserves Adequacy (10%)
        7. Capital Flows (5%)
        8. Credit Quality (5%)
        9. Bond Spread (5%)
        """
        scores = {}

        # 1. DEBT LEVEL (20%)
        debt_gdp = country_data.get('debt_gdp', np.nan)
        if pd.notna(debt_gdp):
            if debt_gdp < 40:
                scores['debt_level'] = 100
            elif debt_gdp < 60:
                scores['debt_level'] = 90
            elif debt_gdp < 80:
                scores['debt_level'] = 75
            elif debt_gdp < 100:
                scores['debt_level'] = 60
            elif debt_gdp < 120:
                scores['debt_level'] = 45
            elif debt_gdp < 150:
                scores['debt_level'] = 30
            else:
                scores['debt_level'] = 15

        # 2. GROWTH DYNAMICS (20%)
        gdp_growth = country_data.get('gdp_growth', np.nan)
        if pd.notna(gdp_growth):
            if gdp_growth > 5:
                scores['growth'] = 100
            elif gdp_growth > 3:
                scores['growth'] = 85
            elif gdp_growth > 2:
                scores['growth'] = 70
            elif gdp_growth > 1:
                scores['growth'] = 50
            elif gdp_growth > 0:
                scores['growth'] = 30
            else:
                scores['growth'] = 10

        # 3. EXTERNAL BALANCE (15%)
        ca_pct_gdp = country_data.get('current_account_pct_gdp', np.nan)
        if pd.notna(ca_pct_gdp):
            if ca_pct_gdp > 3:
                scores['external'] = 100
            elif ca_pct_gdp > 0:
                scores['external'] = 85
            elif ca_pct_gdp > -2:
                scores['external'] = 70
            elif ca_pct_gdp > -4:
                scores['external'] = 50
            elif ca_pct_gdp > -6:
                scores['external'] = 30
            else:
                scores['external'] = 10

        # 4. SAVINGS & INVESTMENT (10%)
        savings = country_data.get('gross_savings', np.nan)
        if pd.notna(savings):
            if savings > 35:
                scores['savings'] = 100
            elif savings > 25:
                scores['savings'] = 85
            elif savings > 20:
                scores['savings'] = 70
            elif savings > 15:
                scores['savings'] = 50
            else:
                scores['savings'] = 30

        # 5. INFLATION STABILITY (10%)
        inflation = country_data.get('inflation', np.nan)
        if pd.notna(inflation):
            if 1.5 <= inflation <= 3:
                scores['inflation'] = 100  # Goldilocks
            elif 1 <= inflation <= 4:
                scores['inflation'] = 80
            elif 0 <= inflation <= 5 or -1 <= inflation < 1:
                scores['inflation'] = 60
            elif 5 < inflation <= 8:
                scores['inflation'] = 35
            else:
                scores['inflation'] = 10  # High inflation or deep deflation

        # 6. FX RESERVES ADEQUACY (10%) - NEW
        fx_pct_gdp = country_data.get('fx_reserves_pct_gdp', np.nan)
        if pd.notna(fx_pct_gdp):
            if fx_pct_gdp > 20:
                scores['fx_reserves'] = 100
            elif fx_pct_gdp > 15:
                scores['fx_reserves'] = 85
            elif fx_pct_gdp > 10:
                scores['fx_reserves'] = 70
            elif fx_pct_gdp > 5:
                scores['fx_reserves'] = 50
            else:
                scores['fx_reserves'] = 25

        # 7. CAPITAL FLOWS (5%) - NEW
        net_fdi_pct = country_data.get('net_fdi_pct_gdp', np.nan)
        if pd.notna(net_fdi_pct):
            if net_fdi_pct > 3:
                scores['capital_flows'] = 100
            elif net_fdi_pct > 1:
                scores['capital_flows'] = 80
            elif net_fdi_pct > 0:
                scores['capital_flows'] = 60
            elif net_fdi_pct > -2:
                scores['capital_flows'] = 40
            else:
                scores['capital_flows'] = 20

        # 8. CREDIT QUALITY (5%) - NEW
        credit_score = country_data.get('credit_rating_score', np.nan)
        if pd.notna(credit_score):
            scores['credit'] = credit_score

        # 9. BOND SPREAD (5%) - NEW
        bond_spread = country_data.get('estimated_bond_spread', np.nan)
        if pd.notna(bond_spread):
            if bond_spread < 50:
                scores['spread'] = 100
            elif bond_spread < 150:
                scores['spread'] = 80
            elif bond_spread < 300:
                scores['spread'] = 60
            elif bond_spread < 500:
                scores['spread'] = 40
            else:
                scores['spread'] = 20

        # CALCULATE WEIGHTED SCORE
        weights = {
            'debt_level': 0.20,
            'growth': 0.20,
            'external': 0.15,
            'savings': 0.10,
            'inflation': 0.10,
            'fx_reserves': 0.10,
            'capital_flows': 0.05,
            'credit': 0.05,
            'spread': 0.05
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
        Generate enhanced investment signal
        """
        if pd.isna(sustainability_score):
            return "INSUFFICIENT DATA", "gray", 0

        if sustainability_score >= 85:
            return "STRONG BUY", "darkgreen", 5
        elif sustainability_score >= 70:
            return "BUY", "green", 4
        elif sustainability_score >= 55:
            return "HOLD", "orange", 3
        elif sustainability_score >= 40:
            return "SELL", "red", 2
        else:
            return "STRONG SELL", "darkred", 1

    def analyze_all_countries_latest(self):
        """
        Analyze all countries using latest available data
        """
        if self.df is None:
            print("No data loaded. Run load_all_countries() first.")
            return None

        # Get latest year for each country
        latest_data = self.df.loc[self.df.groupby('country')['year'].idxmax()]

        results = []

        print("\n" + "= " *120)
        print(f"DEBT CYCLE INVESTMENT SIGNALS - LATEST DATA")
        print("= " *120)
        print(f"{'Country':<8} {'Year':<6} {'Score':<7} {'Signal':<15} {'Debt/GDP':<10} {'Growth':<9} "
              f"{'CA/GDP':<9} {'FX/GDP':<9} {'Spread':<8}")
        print("- " *120)

        for _, row in latest_data.iterrows():
            country = row['country']
            year = row['year']

            # Calculate score
            score, components = self.calculate_enhanced_debt_sustainability_score(row)

            # Generate signal
            signal, color, rank = self.generate_investment_signal(score)

            # Format output
            print(f"{country:<8} {year:<6.0f} {score:>6.1f}  {signal:<15} "
                  f"{row.get('debt_gdp', np.nan):>9.1f}% {row.get('gdp_growth', np.nan):>8.1f}% "
                  f"{row.get('current_account_pct_gdp', np.nan):>8.1f}% "
                  f"{row.get('fx_reserves_pct_gdp', np.nan):>8.1f}% "
                  f"{row.get('estimated_bond_spread', np.nan):>7.0f}")

            results.append({
                'country': country,
                'year': year,
                'sustainability_score': score,
                'signal': signal,
                'signal_rank': rank,
                'debt_gdp': row.get('debt_gdp'),
                'gdp_growth': row.get('gdp_growth'),
                'inflation': row.get('inflation'),
                'current_account_pct_gdp': row.get('current_account_pct_gdp'),
                'gross_savings': row.get('gross_savings'),
                'fx_reserves_pct_gdp': row.get('fx_reserves_pct_gdp'),
                'net_fdi_pct_gdp': row.get('net_fdi_pct_gdp'),
                'credit_rating_score': row.get('credit_rating_score'),
                'estimated_bond_spread': row.get('estimated_bond_spread'),
                **{f'component_{k}': v for k, v in components.items()}
            })

        print("= " *120)

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('sustainability_score', ascending=False)

        return results_df

    def analyze_historical_trend(self, country, years_back=10):
        """
        Analyze trend for a specific country
        """
        country_data = self.df[self.df['country'] == country].copy()

        if country_data.empty:
            print(f"No data for {country}")
            return None

        # Get recent years
        latest_year = country_data['year'].max()
        start_year = latest_year - years_back
        recent_data = country_data[country_data['year'] >= start_year].copy()

        # Calculate scores for each year
        scores = []
        for _, row in recent_data.iterrows():
            score, _ = self.calculate_enhanced_debt_sustainability_score(row)
            scores.append(score)

        recent_data['sustainability_score'] = scores

        # Calculate trend
        if len(scores) > 1:
            trend = np.polyfit(range(len(scores)), scores, 1)[0]
            if trend > 2:
                trend_str = "IMPROVING ↑"
            elif trend < -2:
                trend_str = "DETERIORATING ↓"
            else:
                trend_str = "STABLE →"
        else:
            trend_str = "INSUFFICIENT DATA"

        return recent_data, trend_str

    def export_signals_to_csv(self, results_df):
        """
        Export investment signals to CSV
        """
        if results_df is None or results_df.empty:
            print("No results to export")
            return

        # Current signals
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"investment_signals_{timestamp}.csv"
        filepath = os.path.join(self.output_folder, filename)

        results_df.to_csv(filepath, index=False)
        print(f"\n✓ Investment signals exported to: {filepath}")

        # Also create a "latest" version that gets overwritten
        latest_filepath = os.path.join(self.output_folder, "investment_signals_latest.csv")
        results_df.to_csv(latest_filepath, index=False)
        print(f"✓ Latest signals saved to: {latest_filepath}")

        return filepath

    def create_dashboard_all_countries(self, results_df):
        """
        Create comprehensive dashboard for all countries
        """
        if results_df is None or results_df.empty:
            return

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Investment Signal Summary
        ax1 = fig.add_subplot(gs[0, 0])
        signal_counts = results_df['signal'].value_counts()
        colors_map = {'STRONG BUY': 'darkgreen', 'BUY': 'green', 'HOLD': 'orange',
                      'SELL': 'red', 'STRONG SELL': 'darkred'}
        colors = [colors_map.get(s, 'gray') for s in signal_counts.index]
        ax1.bar(signal_counts.index, signal_counts.values, color=colors)
        ax1.set_title('Investment Signal Distribution', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Countries')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 2. Sustainability Scores
        ax2 = fig.add_subplot(gs[0, 1])
        results_sorted = results_df.sort_values('sustainability_score', ascending=True)
        bars = ax2.barh(results_sorted['country'], results_sorted['sustainability_score'])
        for i, bar in enumerate(bars):
            score = results_sorted.iloc[i]['sustainability_score']
            if score >= 70:
                bar.set_color('green')
            elif score >= 55:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        ax2.set_xlabel('Sustainability Score')
        ax2.set_title('Country Rankings by Score', fontsize=14, fontweight='bold')
        ax2.axvline(x=70, color='green', linestyle='--', alpha=0.5)
        ax2.axvline(x=55, color='orange', linestyle='--', alpha=0.5)

        # 3. Debt vs Growth
        ax3 = fig.add_subplot(gs[0, 2])
        scatter = ax3.scatter(results_df['gdp_growth'], results_df['debt_gdp'],
                              c=results_df['sustainability_score'], cmap='RdYlGn',
                              s=200, alpha=0.6, edgecolors='black')
        for _, row in results_df.iterrows():
            ax3.annotate(row['country'], (row['gdp_growth'], row['debt_gdp']),
                         fontsize=9, ha='center')
        ax3.set_xlabel('GDP Growth (%)')
        ax3.set_ylabel('Debt/GDP (%)')
        ax3.set_title('Debt Burden vs Growth', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Score')

        # 4. External Balance
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.barh(results_sorted['country'], results_sorted['current_account_pct_gdp'])
        ax4.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax4.set_xlabel('Current Account (% GDP)')
        ax4.set_title('External Balance', fontsize=14, fontweight='bold')

        # 5. FX Reserves Adequacy
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.barh(results_sorted['country'], results_sorted['fx_reserves_pct_gdp'],
                 color='steelblue')
        ax5.set_xlabel('FX Reserves (% GDP)')
        ax5.set_title('Foreign Exchange Reserve Cushion', fontsize=14, fontweight='bold')

        # 6. Bond Spreads
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.barh(results_sorted['country'], results_sorted['estimated_bond_spread'],
                 color='coral')
        ax6.set_xlabel('Spread (bps over US)')
        ax6.set_title('Sovereign Bond Spreads', fontsize=14, fontweight='bold')

        # 7. Component Scores Heatmap
        ax7 = fig.add_subplot(gs[2, :])
        component_cols = [c for c in results_df.columns if c.startswith('component_')]
        if component_cols:
            heatmap_data = results_df[['country'] + component_cols].set_index('country')
            heatmap_data.columns = [c.replace('component_', '').upper() for c in component_cols]
            sns.heatmap(heatmap_data.T, annot=True, fmt='.0f', cmap='RdYlGn',
                        center=50, vmin=0, vmax=100, ax=ax7, cbar_kws={'label': 'Score'})
            ax7.set_title('Component Score Breakdown (0-100)', fontsize=14, fontweight='bold')

        plt.suptitle('Debt Cycle Investment Analysis Dashboard',
                     fontsize=18, fontweight='bold', y=0.995)

        # Save
        filepath = os.path.join(self.output_folder, 'investment_dashboard.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Dashboard saved to: {filepath}")

        plt.close()

    def generate_country_report(self, country, years_back=20):
        """
        Generate detailed report for a specific country
        """
        country_data = self.df[self.df['country'] == country].copy()

        if country_data.empty:
            print(f"No data for {country}")
            return

        # Get recent data
        latest_year = country_data['year'].max()
        start_year = latest_year - years_back
        recent_data = country_data[country_data['year'] >= start_year].copy()

        # Calculate scores over time
        scores = []
        signals = []
        for _, row in recent_data.iterrows():
            score, _ = self.calculate_enhanced_debt_sustainability_score(row)
            signal, _, _ = self.generate_investment_signal(score)
            scores.append(score)
            signals.append(signal)

        recent_data['sustainability_score'] = scores
        recent_data['signal'] = signals

        # Export country-specific report
        filename = f"{country}_detailed_analysis.csv"
        filepath = os.path.join(self.output_folder, filename)
        recent_data.to_csv(filepath, index=False)
        print(f"✓ {country} detailed report: {filepath}")

        return recent_data


# Main execution
if __name__ == "__main__":
    print("= " *80)
    print("DEBT CYCLE INVESTMENT SIGNAL GENERATOR V2.0")
    print("= " *80)

    # Initialize analyzer
    analyzer = DebtCycleAnalyzerV2(
        data_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"
    )

    # Load all country data
    if analyzer.load_all_countries():

        # Generate investment signals
        results = analyzer.analyze_all_countries_latest()

        if results is not None:
            # Export signals
            analyzer.export_signals_to_csv(results)

            # Create dashboard
            print("\nGenerating dashboard...")
            analyzer.create_dashboard_all_countries(results)

            # Generate detailed reports for top/bottom countries
            print("\nGenerating detailed country reports...")
            top_countries = results.nlargest(3, 'sustainability_score')['country'].tolist()
            bottom_countries = results.nsmallest(3, 'sustainability_score')['country'].tolist()

            for country in top_countries + bottom_countries:
                analyzer.generate_country_report(country, years_back=20)

            print("\n" + "= " *80)
            print("ANALYSIS COMPLETE")
            print("= " *80)
            print(f"\nAll output files saved to: {analyzer.output_folder}")
            print("\nFiles generated:")
            print("  1. investment_signals_latest.csv - Latest signals for all countries")
            print("  2. investment_dashboard.png - Comprehensive visual analysis")
            print("  3. [COUNTRY]_detailed_analysis.csv - 20-year trends for key countries")
            print("\n" + "= " *80)
    else:
        print("\nPlease run the Enhanced Data Fetcher script first to download data.")
        print("= " *80)