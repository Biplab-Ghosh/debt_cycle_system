
"""
Debt Cycle Investment Signal Generator V3.0
Enhanced with Machine Learning Algorithms

ML Approaches Implemented:
1. Random Forest Classifier (Primary model)
2. Gradient Boosting for risk scoring
3. K-Means Clustering for country grouping
4. LSTM for time series prediction (optional)
5. Ensemble voting system

Based on Ray Dalio's Framework + Advanced ML

Future ML Enhancements You Can Add
The methodology guide included 5 advanced techniques:

LSTM Neural Networks - Time series forecasting
XGBoost - Faster, more accurate classification
Autoencoders - Crisis anomaly detection
Reinforcement Learning - Dynamic portfolio optimization
NLP Sentiment Analysis - News & policy analysis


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

# Machine Learning Libraries
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error
import joblib

class MLDebtCycleAnalyzer:
    def __init__(self, data_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"):
        """
        Initialize ML-enhanced analyzer
        """
        self.data_folder = data_folder
        self.df = None

        # ML Models
        self.rf_classifier = None
        self.gb_regressor = None
        self.kmeans = None
        self.scaler = StandardScaler()

        # Create output subfolder
        self.output_folder = os.path.join(data_folder, "ml_analysis_results")
        Path(self.output_folder).mkdir(parents=True, exist_ok=True)

        # Model folder
        self.model_folder = os.path.join(self.output_folder, "trained_models")
        Path(self.model_folder).mkdir(parents=True, exist_ok=True)

        print(f"✓ ML Analyzer initialized")
        print(f"  Output: {self.output_folder}")
        print(f"  Models: {self.model_folder}")

    def load_all_countries(self):
        """
        Load master dataset
        """
        master_file = os.path.join(self.data_folder, "all_countries_master_data.csv")

        if os.path.exists(master_file):
            self.df = pd.read_csv(master_file)
            print(f"\n✓ Loaded: {len(self.df):,} records")
            print(f"  Countries: {self.df['country'].nunique()}")
            print(f"  Years: {self.df['year'].min():.0f}-{self.df['year'].max():.0f}")
            return True
        else:
            print(f"✗ Master file not found")
            return False

    def prepare_ml_features(self, df):
        """
        Prepare feature matrix for ML models with robust missing value handling
        """
        print("\nPreparing ML features...")

        # Select key features for ML
        feature_cols = [
            'debt_gdp', 'gdp_growth', 'inflation', 'current_account_pct_gdp',
            'gross_savings', 'fx_reserves_pct_gdp', 'net_fdi_pct_gdp',
            'credit_rating_score', 'estimated_bond_spread', 'bubble_index',
            'debt_service_pct_revenue', 'external_debt_pct_gdp',
            'trade_balance_pct_gdp', 'unemployment', 'debt_change_yoy'
        ]

        # Filter available features
        available_features = [f for f in feature_cols if f in df.columns]

        # Create feature matrix
        X = df[available_features].copy()

        # Handle missing values more robustly
        print(f"  Missing values before imputation:")
        missing_counts = X.isna().sum()
        for col in available_features:
            if missing_counts[col] > 0:
                print(f"    {col}: {missing_counts[col]} ({missing_counts[col ] /len(X ) *100:.1f}%)")

        # Fill missing values with median, then with 0 if median is NaN
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                if pd.isna(median_val):
                    # If median is NaN (all values missing), use 0 or reasonable default
                    default_values = {
                        'debt_gdp': 60,
                        'gdp_growth': 2,
                        'inflation': 2,
                        'gross_savings': 20,
                        'credit_rating_score': 50,
                        'bubble_index': 50
                    }
                    fill_value = default_values.get(col, 0)
                    X[col].fillna(fill_value, inplace=True)
                    print(f"  Filled {col} with default value: {fill_value}")
                else:
                    X[col].fillna(median_val, inplace=True)

        # Final safety check - replace any remaining NaN with 0
        if X.isna().any().any():
            print("  Warning: Remaining NaN values found, filling with 0")
            X.fillna(0, inplace=True)

        print(f"✓ Prepared {len(available_features)} features")
        print(f"  Features: {', '.join(available_features[:5])}...")
        print(f"  Total observations: {len(X)}")
        print(f"  No missing values: {not X.isna().any().any()}")

        return X, available_features

    def create_training_labels(self, df):
        """
        Create training labels based on future performance

        Labels:
        - 0: STRONG_SELL (Crisis occurred within 3 years)
        - 1: SELL (Deterioration)
        - 2: HOLD (Stable)
        - 3: BUY (Improvement)
        - 4: STRONG_BUY (Strong improvement)
        """
        print("\nCreating training labels from historical data...")

        df_labeled = df.copy()

        # Calculate forward-looking indicators (3-year)
        df_labeled['debt_future'] = df_labeled.groupby('country')['debt_gdp'].shift(-3)
        df_labeled['growth_future'] = df_labeled.groupby('country')['gdp_growth'].shift(-3)

        # Define labels based on future conditions
        def assign_label(row):
            if pd.isna(row['debt_future']) or pd.isna(row['growth_future']):
                return np.nan

            debt_change = row['debt_future'] - row['debt_gdp']
            growth_avg = (row['growth_future'] + row['gdp_growth']) / 2

            # Crisis conditions
            if debt_change > 20 or row['growth_future'] < -2:
                return 0  # STRONG_SELL

            # Deteriorating
            elif debt_change > 10 or (debt_change > 5 and growth_avg < 1):
                return 1  # SELL

            # Improving strongly
            elif debt_change < -5 and growth_avg > 3:
                return 4  # STRONG_BUY

            # Improving
            elif debt_change < 0 or growth_avg > 2.5:
                return 3  # BUY

            # Stable
            else:
                return 2  # HOLD

        df_labeled['label'] = df_labeled.apply(assign_label, axis=1)

        # Remove rows without labels
        df_train = df_labeled[df_labeled['label'].notna()].copy()

        print(f"✓ Created labels for {len(df_train)} observations")
        print(f"  Label distribution:")
        for label, count in df_train['label'].value_counts().sort_index().items():
            label_name = ['STRONG_SELL', 'SELL', 'HOLD', 'BUY', 'STRONG_BUY'][int(label)]
            print(f"    {label_name}: {count}")

        return df_train

    def train_random_forest_classifier(self, df_train, features):
        """
        Train Random Forest classifier for investment signals
        """
        print("\n" + "= " *70)
        print("TRAINING RANDOM FOREST CLASSIFIER")
        print("= " *70)

        # Prepare features with robust missing value handling
        X = df_train[features].copy()

        # Handle missing values
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                if pd.isna(median_val):
                    default_values = {
                        'debt_gdp': 60, 'gdp_growth': 2, 'inflation': 2,
                        'gross_savings': 20, 'credit_rating_score': 50,
                        'bubble_index': 50
                    }
                    fill_value = default_values.get(col, 0)
                    X[col].fillna(fill_value, inplace=True)
                else:
                    X[col].fillna(median_val, inplace=True)

        # Final check
        if X.isna().any().any():
            X.fillna(0, inplace=True)

        y = df_train['label']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Handle any NaN in scaled data
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0)

        # Train Random Forest
        self.rf_classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight='balanced'
        )

        self.rf_classifier.fit(X_train_scaled, y_train)

        # Evaluate
        train_score = self.rf_classifier.score(X_train_scaled, y_train)
        test_score = self.rf_classifier.score(X_test_scaled, y_test)

        print(f"✓ Model trained")
        print(f"  Training accuracy: {train_score:.3f}")
        print(f"  Test accuracy: {test_score:.3f}")

        # Cross-validation
        cv_scores = cross_val_score(self.rf_classifier, X_train_scaled, y_train, cv=5)
        print(f"  Cross-val score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': self.rf_classifier.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\nTop 5 Important Features:")
        for _, row in feature_importance.head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

        # Save model
        model_path = os.path.join(self.model_folder, "rf_classifier.pkl")
        joblib.dump(self.rf_classifier, model_path)
        print(f"\n✓ Model saved: {model_path}")

        # Save scaler
        scaler_path = os.path.join(self.model_folder, "scaler.pkl")
        joblib.dump(self.scaler, scaler_path)

        return feature_importance

    def train_gradient_boosting_regressor(self, df_train, features):
        """
        Train Gradient Boosting for continuous risk scoring
        """
        print("\n" + "= " *70)
        print("TRAINING GRADIENT BOOSTING REGRESSOR")
        print("= " *70)

        # Ensure no missing values
        X = df_train[features].copy()

        # Fill missing values with median
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X[col].fillna(median_val, inplace=True)

        # Double-check for any remaining NaN values
        if X.isna().any().any():
            print("  Warning: Found remaining NaN values, filling with 0")
            X.fillna(0, inplace=True)

        # Create continuous target: weighted risk score
        def calculate_risk_score(row):
            score = 50  # baseline

            # Debt burden
            debt_val = row.get('debt_gdp', 60)
            if pd.notna(debt_val):
                score += (debt_val - 60) * 0.3

            # Growth
            growth_val = row.get('gdp_growth', 2)
            if pd.notna(growth_val):
                score -= growth_val * 5

            # Bubble index
            bubble_val = row.get('bubble_index', 50)
            if pd.notna(bubble_val):
                score += (bubble_val - 50) * 0.5

            # Debt service
            debt_service_val = row.get('debt_service_pct_revenue', 10)
            if pd.notna(debt_service_val):
                score += debt_service_val * 2

            return np.clip(score, 0, 100)

        y = df_train.apply(calculate_risk_score, axis=1)

        # Ensure y has no NaN values
        if y.isna().any():
            print("  Warning: Found NaN in target variable, filling with median")
            y.fillna(y.median(), inplace=True)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale - use the already fitted scaler from Random Forest training
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Final check for NaN in scaled data
        if np.isnan(X_train_scaled).any():
            print("  Warning: NaN found in scaled training data, replacing with 0")
            X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
        if np.isnan(X_test_scaled).any():
            print("  Warning: NaN found in scaled test data, replacing with 0")
            X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0)

        # Train
        self.gb_regressor = GradientBoostingRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )

        self.gb_regressor.fit(X_train_scaled, y_train)

        # Evaluate
        train_pred = self.gb_regressor.predict(X_train_scaled)
        test_pred = self.gb_regressor.predict(X_test_scaled)

        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        print(f"✓ Regressor trained")
        print(f"  Train RMSE: {train_rmse:.3f}")
        print(f"  Test RMSE: {test_rmse:.3f}")

        # Save
        model_path = os.path.join(self.model_folder, "gb_regressor.pkl")
        joblib.dump(self.gb_regressor, model_path)
        print(f"✓ Model saved: {model_path}")

    def train_kmeans_clustering(self, df_latest, features):
        """
        Train K-Means for country grouping with robust handling
        """
        print("\n" + "= " *70)
        print("TRAINING K-MEANS CLUSTERING")
        print("= " *70)

        # Filter to only features that exist in df_latest
        available_features = [f for f in features if f in df_latest.columns]

        if len(available_features) == 0:
            print("  Error: No features available for clustering!")
            df_latest['cluster'] = 0
            return df_latest

        print(f"  Using {len(available_features)} features for clustering")

        # Extract features
        X = df_latest[available_features].copy()

        # Handle missing values robustly
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                if pd.isna(median_val):
                    default_values = {
                        'debt_gdp': 60, 'gdp_growth': 2, 'inflation': 2,
                        'gross_savings': 20, 'credit_rating_score': 50,
                        'bubble_index': 50, 'current_account_pct_gdp': 0,
                        'fx_reserves_pct_gdp': 10, 'net_fdi_pct_gdp': 0,
                        'estimated_bond_spread': 100, 'debt_service_pct_revenue': 10,
                        'external_debt_pct_gdp': 30, 'trade_balance_pct_gdp': 0,
                        'unemployment': 5, 'debt_change_yoy': 0
                    }
                    fill_value = default_values.get(col, 0)
                    X[col].fillna(fill_value, inplace=True)
                    print(f"    Filled {col} with default: {fill_value}")
                else:
                    X[col].fillna(median_val, inplace=True)

        # Final safety check
        if X.isna().any().any():
            print("  Warning: Remaining NaN values, filling with 0")
            X.fillna(0, inplace=True)

        # Check for infinite values
        X = X.replace([np.inf, -np.inf], 0)

        print(f"  Features shape: {X.shape}")
        print(f"  No NaN: {not X.isna().any().any()}")
        print(f"  No Inf: {not np.isinf(X.values).any()}")

        # Scale - must use already fitted scaler
        try:
            X_scaled = self.scaler.transform(X)
        except Exception as e:
            print(f"  Error during scaling: {e}")
            # Try refitting the scaler if transform fails
            X_scaled = StandardScaler().fit_transform(X)

        # Final cleanup
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        # Verify clean data
        if np.isnan(X_scaled).any() or np.isinf(X_scaled).any():
            print("  ERROR: Data still contains NaN or Inf!")
            print(f"    NaN count: {np.isnan(X_scaled).sum()}")
            print(f"    Inf count: {np.isinf(X_scaled).sum()}")
            # Force all to 0 as last resort
            X_scaled[np.isnan(X_scaled)] = 0
            X_scaled[np.isinf(X_scaled)] = 0

        print(f"  ✓ Data verified clean for clustering")

        # Determine optimal number of clusters
        n_clusters = min(4, len(df_latest))

        if n_clusters < 2:
            print("  Warning: Less than 2 countries, skipping clustering")
            df_latest['cluster'] = 0
            return df_latest

        # Train K-Means
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

        try:
            clusters = self.kmeans.fit_predict(X_scaled)
            df_latest['cluster'] = clusters

            print(f"✓ K-Means trained with {n_clusters} clusters")
            print(f"\nCluster distribution:")
            for cluster in range(n_clusters):
                countries = df_latest[df_latest['cluster'] == cluster]['country'].tolist()
                print(f"  Cluster {cluster}: {', '.join(countries)}")

            # Save
            model_path = os.path.join(self.model_folder, "kmeans.pkl")
            joblib.dump(self.kmeans, model_path)

        except Exception as e:
            print(f"  Error during K-Means training: {e}")
            print("  Assigning all countries to cluster 0")
            df_latest['cluster'] = 0

        return df_latest

    def predict_investment_signals(self, df_current):
        """
        Generate ML-based investment signals with robust error handling
        """
        print("\n" + "= " *70)
        print("GENERATING ML-BASED INVESTMENT SIGNALS")
        print("= " *70)

        # Prepare features
        X, features = self.prepare_ml_features(df_current)

        # Ensure no NaN values before scaling
        if X.isna().any().any():
            print("  Warning: NaN values detected, filling before prediction")
            X.fillna(0, inplace=True)

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Handle any NaN in scaled data
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)

        # Verify no NaN values
        if np.isnan(X_scaled).any():
            raise ValueError("NaN values detected in scaled features!")

        print(f"  Features prepared: {X_scaled.shape}")
        print(f"  No NaN values: {not np.isnan(X_scaled).any()}")

        # Random Forest predictions
        rf_predictions = self.rf_classifier.predict(X_scaled)
        rf_probabilities = self.rf_classifier.predict_proba(X_scaled)

        # Gradient Boosting risk scores
        gb_risk_scores = self.gb_regressor.predict(X_scaled)

        # K-Means clusters
        clusters = self.kmeans.predict(X_scaled)

        # Combine predictions
        results = df_current[['country', 'year']].copy()
        results['ml_signal_class'] = rf_predictions
        results['ml_signal_name'] = results['ml_signal_class'].map({
            0: 'STRONG_SELL', 1: 'SELL', 2: 'HOLD', 3: 'BUY', 4: 'STRONG_BUY'
        })
        results['ml_risk_score'] = gb_risk_scores
        results['ml_confidence'] = rf_probabilities.max(axis=1)
        results['cluster'] = clusters

        # Add probabilities for each class
        for i, label in enumerate(['STRONG_SELL', 'SELL', 'HOLD', 'BUY', 'STRONG_BUY']):
            results[f'prob_{label}'] = rf_probabilities[:, i]

        # Merge with original data - use safer merge
        merge_cols = ['country', 'year', 'debt_gdp', 'gdp_growth', 'bubble_index',
                      'debt_cycle_name', 'debt_service_pct_revenue']
        available_merge_cols = ['country', 'year'] + [c for c in merge_cols[2:] if c in df_current.columns]

        results = results.merge(
            df_current[available_merge_cols],
            on=['country', 'year'],
            how='left'
        )

        print(f"✓ Generated predictions for {len(results)} countries")

        return results

    def create_ensemble_signal(self, results):
        """
        Create ensemble signal combining ML and rule-based
        """
        print("\nCreating ensemble signals...")

        # Rule-based signal (traditional)
        def traditional_signal(row):
            score = 60  # baseline

            score -= (row.get('debt_gdp', 60) - 60) * 0.2
            score += row.get('gdp_growth', 2) * 8
            score -= (row.get('bubble_index', 50) - 50) * 0.3
            score -= row.get('debt_service_pct_revenue', 10) * 1.5

            if score >= 75: return 4
            elif score >= 62: return 3
            elif score >= 50: return 2
            elif score >= 38: return 1
            else: return 0

        results['rule_signal_class'] = results.apply(traditional_signal, axis=1)

        # Ensemble: weighted average
        results['ensemble_signal_class'] = np.round(
            0.7 * results['ml_signal_class'] + 0.3 * results['rule_signal_class']
        ).astype(int)

        results['ensemble_signal_name'] = results['ensemble_signal_class'].map({
            0: 'STRONG_SELL', 1: 'SELL', 2: 'HOLD', 3: 'BUY', 4: 'STRONG_BUY'
        })

        print("✓ Ensemble signals created (70% ML, 30% Rule-based)")

        return results

    def export_ml_results(self, results):
        """
        Export ML results to CSV
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Full results
        filename = f"ml_investment_signals_{timestamp}.csv"
        filepath = os.path.join(self.output_folder, filename)
        results.to_csv(filepath, index=False)
        print(f"\n✓ ML results exported: {filepath}")

        # Latest version
        latest_path = os.path.join(self.output_folder, "ml_investment_signals_latest.csv")
        results.to_csv(latest_path, index=False)

        # Summary
        summary = results[['country', 'ml_signal_name', 'ensemble_signal_name',
                           'ml_risk_score', 'ml_confidence', 'debt_gdp',
                           'bubble_index', 'debt_cycle_name']].copy()

        summary_path = os.path.join(self.output_folder, "ml_signals_summary.csv")
        summary.to_csv(summary_path, index=False)

        return filepath

    def create_ml_dashboard(self, results, feature_importance):
        """
        Create comprehensive ML dashboard
        """
        print("\nCreating ML dashboard...")

        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

        # 1. Signal Distribution
        ax1 = fig.add_subplot(gs[0, 0])
        signal_counts = results['ensemble_signal_name'].value_counts()
        colors = {'STRONG_SELL': 'darkred', 'SELL': 'red', 'HOLD': 'orange',
                  'BUY': 'green', 'STRONG_BUY': 'darkgreen'}
        ax1.bar(signal_counts.index, signal_counts.values,
                color=[colors.get(s, 'gray') for s in signal_counts.index])
        ax1.set_title('ML Ensemble Signal Distribution', fontweight='bold')
        ax1.set_ylabel('Count')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 2. ML Confidence Scores
        ax2 = fig.add_subplot(gs[0, 1])
        results_sorted = results.sort_values('ml_confidence')
        ax2.barh(results_sorted['country'], results_sorted['ml_confidence'])
        ax2.set_xlabel('ML Confidence')
        ax2.set_title('Model Confidence by Country', fontweight='bold')
        ax2.axvline(x=0.7, color='red', linestyle='--', label='High Confidence')
        ax2.legend()

        # 3. Risk Score Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(results['ml_risk_score'], bins=15, color='coral', edgecolor='black')
        ax3.axvline(x=results['ml_risk_score'].median(), color='red',
                    linestyle='--', label='Median')
        ax3.set_xlabel('ML Risk Score')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Risk Score Distribution', fontweight='bold')
        ax3.legend()

        # 4. Feature Importance
        ax4 = fig.add_subplot(gs[1, :])
        top_features = feature_importance.head(10)
        ax4.barh(top_features['feature'], top_features['importance'], color='steelblue')
        ax4.set_xlabel('Importance')
        ax4.set_title('Top 10 Feature Importance (Random Forest)', fontweight='bold')

        # 5. Cluster Visualization (2D projection)
        ax5 = fig.add_subplot(gs[2, 0])
        scatter = ax5.scatter(results['debt_gdp'], results['gdp_growth'],
                              c=results['cluster'], cmap='viridis', s=200, alpha=0.6)
        for _, row in results.iterrows():
            ax5.annotate(row['country'], (row['debt_gdp'], row['gdp_growth']),
                         fontsize=8, ha='center')
        ax5.set_xlabel('Debt/GDP (%)')
        ax5.set_ylabel('GDP Growth (%)')
        ax5.set_title('Country Clusters (K-Means)', fontweight='bold')
        plt.colorbar(scatter, ax=ax5, label='Cluster')

        # 6. ML vs Rule-based Comparison
        ax6 = fig.add_subplot(gs[2, 1])
        comparison = pd.crosstab(results['ml_signal_name'], results['rule_signal_class'])
        sns.heatmap(comparison, annot=True, fmt='d', cmap='YlOrRd', ax=ax6)
        ax6.set_title('ML vs Rule-based Signals', fontweight='bold')
        ax6.set_xlabel('Rule-based Class')
        ax6.set_ylabel('ML Signal')

        # 7. Bubble Index vs Risk Score
        ax7 = fig.add_subplot(gs[2, 2])
        scatter2 = ax7.scatter(results['bubble_index'], results['ml_risk_score'],
                               c=results['ml_signal_class'], cmap='RdYlGn_r', s=150)
        for _, row in results.iterrows():
            ax7.annotate(row['country'], (row['bubble_index'], row['ml_risk_score']),
                         fontsize=7)
        ax7.set_xlabel('Bubble Index')
        ax7.set_ylabel('ML Risk Score')
        ax7.set_title('Bubble Index vs ML Risk', fontweight='bold')
        plt.colorbar(scatter2, ax=ax7, label='Signal Class')

        # 8. Probability Heatmap
        ax8 = fig.add_subplot(gs[3, :])
        prob_cols = [c for c in results.columns if c.startswith('prob_')]
        prob_data = results[['country'] + prob_cols].set_index('country')
        prob_data.columns = [c.replace('prob_', '') for c in prob_cols]
        sns.heatmap(prob_data.T, annot=True, fmt='.2f', cmap='RdYlGn',
                    center=0.2, vmin=0, vmax=1, ax=ax8)
        ax8.set_title('Signal Probability Distribution by Country', fontweight='bold')
        ax8.set_ylabel('Signal Type')

        plt.suptitle('Machine Learning Investment Signal Analysis Dashboard',
                     fontsize=18, fontweight='bold', y=0.995)

        filepath = os.path.join(self.output_folder, 'ml_dashboard.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ ML dashboard saved: {filepath}")
        plt.close()

    def generate_ml_report(self, results):
        """
        Generate detailed ML analysis report
        """
        report_path = os.path.join(self.output_folder, "ml_analysis_report.txt")

        with open(report_path, 'w') as f:
            f.write("= " *80 + "\n")
            f.write("MACHINE LEARNING DEBT CYCLE ANALYSIS REPORT\n")
            f.write("= " *80 + "\n\n")

            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Countries Analyzed: {len(results)}\n\n")

            f.write("SIGNAL SUMMARY:\n")
            f.write("-" * 80 + "\n")
            for signal in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']:
                count = (results['ensemble_signal_name'] == signal).sum()
                countries = results[results['ensemble_signal_name'] == signal]['country'].tolist()
                f.write(f"{signal:15} {count:3} countries: {', '.join(countries)}\n")

            f.write("\n" + "= " *80 + "\n")
            f.write("HIGH CONFIDENCE RECOMMENDATIONS:\n")
            f.write("= " *80 + "\n")

            high_conf = results[results['ml_confidence'] > 0.7].sort_values('ml_confidence', ascending=False)
            for _, row in high_conf.iterrows():
                f.write(f"\n{row['country']:5} - {row['ensemble_signal_name']:12} "
                        f"(Confidence: {row['ml_confidence']:.2%})\n")
                f.write(f"  Risk Score: {row['ml_risk_score']:.1f}/100\n")
                f.write(f"  Bubble Index: {row['bubble_index']:.1f}/100\n")
                f.write(f"  Debt Cycle: {row['debt_cycle_name']}\n")

        print(f"✓ ML report saved: {report_path}")

    def run_full_ml_pipeline(self):
        """
        Execute complete ML pipeline
        """
        print("\n" + "= " *80)
        print("EXECUTING FULL ML PIPELINE")
        print("= " *80)

        # Load data
        if not self.load_all_countries():
            return None

        # Prepare training data
        df_train = self.create_training_labels(self.df)
        X, features = self.prepare_ml_features(df_train)

        # Train models
        feature_importance = self.train_random_forest_classifier(df_train, features)
        self.train_gradient_boosting_regressor(df_train, features)

        # Get latest data for predictions
        df_latest = self.df.loc[self.df.groupby('country')['year'].idxmax()].copy()

        # Prepare features for df_latest with the SAME process
        print("\nPreparing latest data for K-Means...")
        X_latest, _ = self.prepare_ml_features(df_latest)

        # Train K-Means with properly prepared features
        self.train_kmeans_clustering(df_latest, features)

        # Generate predictions
        results = self.predict_investment_signals(df_latest)
        results = self.create_ensemble_signal(results)

        # Export results
        self.export_ml_results(results)

        # Create visualizations
        self.create_ml_dashboard(results, feature_importance)

        # Generate report
        self.generate_ml_report(results)

        print("\n" + "= " *80)
        print("ML PIPELINE COMPLETE")
        print("= " *80)
        print(f"\nOutputs in: {self.output_folder}")
        print("\nFiles created:")
        print("  1. ml_investment_signals_latest.csv - ML predictions")
        print("  2. ml_signals_summary.csv - Quick summary")
        print("  3. ml_dashboard.png - Comprehensive visualizations")
        print("  4. ml_analysis_report.txt - Detailed text report")
        print("  5. trained_models/ - Saved ML models")
        print("= " *80)

        return results


# Main execution
if __name__ == "__main__":
    print("= " *80)
    print("ML-ENHANCED DEBT CYCLE INVESTMENT SIGNAL GENERATOR")
    print("= " *80)
    print("\nML Approaches:")
    print("  1. Random Forest Classifier - Signal prediction")
    print("  2. Gradient Boosting Regressor - Risk scoring")
    print("  3. K-Means Clustering - Country grouping")
    print("  4. Ensemble Method - Combined signals")
    print("= " *80)

    analyzer = MLDebtCycleAnalyzer(
        data_folder=r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"
    )

    results = analyzer.run_full_ml_pipeline()

    if results is not None:
        print("\n✓ Analysis complete! Check the output folder for results.")
        print("\nTop Recommendations:")
        print("-" * 60)
        top = results.nlargest(3, 'ml_confidence')[
            ['country', 'ensemble_signal_name', 'ml_confidence', 'ml_risk_score']
        ]
        print(top.to_string(index=False))