"""
Table 1: Statistics and Tests (Exact format from reference paper)
Estimates with asterisks are performed on log-return time series,
while the remaining ones are obtained from level data.
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'Data.csv'
OUTPUT_DIR = 'tables/'
SAVE_TABLE = True

# All 8 indices
INDICES = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance', 
           'Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

def load_and_prepare_data(filepath):
    """Load data and calculate log-returns"""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate log-returns
    for col in INDICES:
        if col in df.columns:
            df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
    
    df = df.dropna().reset_index(drop=True)
    print(f"Data loaded: {len(df)} observations\n")
    
    return df

def jarque_bera_test(data):
    """Jarque-Bera test for normality"""
    data_clean = data[~np.isnan(data)]
    jb_stat, jb_pval = stats.jarque_bera(data_clean)
    return jb_stat

def adf_test(data):
    """Augmented Dickey-Fuller test for stationarity"""
    data_clean = data[~np.isnan(data)]
    try:
        adf_result = adfuller(data_clean, autolag='AIC')
        adf_stat = adf_result[0]
        return adf_stat
    except:
        return np.nan

def gph_test(data, max_lag=None):
    """
    Geweke-Porter-Hudak (GPH) test for long memory
    Estimates the fractional differencing parameter d
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if max_lag is None:
        max_lag = int(n ** 0.5)
    
    try:
        from scipy import signal
        freqs, psd = signal.periodogram(data_clean, scaling='spectrum')
        
        m = min(max_lag, len(freqs) // 4)
        freqs_low = freqs[1:m+1]
        psd_low = psd[1:m+1]
        
        x = np.log(4 * np.sin(np.pi * freqs_low) ** 2)
        y = np.log(psd_low)
        
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        
        d_hat = -slope
        return d_hat
    except:
        return np.nan

def bds_test_simple(data, epsilon=None, max_dim=2):
    """
    Simplified BDS test for nonlinearity
    Returns average BDS statistic
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if epsilon is None:
        epsilon = np.std(data_clean, ddof=1)
    
    try:
        bds_stats = []
        
        for m in range(1, max_dim + 1):
            count = 0
            pairs = 0
            
            # Subsample for speed (use every 10th point if n > 1000)
            step = max(1, n // 1000)
            indices = list(range(0, n - m, step))
            
            for i in indices[:min(500, len(indices))]:  # Limit to 500 points
                for j in indices[indices.index(i)+1:min(indices.index(i)+100, len(indices))]:
                    if j <= i:
                        continue
                    
                    is_close = True
                    for k in range(m):
                        if abs(data_clean[i + k] - data_clean[j + k]) > epsilon:
                            is_close = False
                            break
                    
                    if is_close:
                        count += 1
                    pairs += 1
            
            if pairs > 0:
                c_m = count / pairs
                if c_m > 0:
                    bds_stat = np.sqrt(n) * (c_m - c_m ** m)
                    bds_stats.append(abs(bds_stat))
        
        return np.mean(bds_stats) if len(bds_stats) > 0 else np.nan
    except:
        return np.nan

def count_outliers(data):
    """Count outliers using IQR method"""
    data_clean = data[~np.isnan(data)]
    
    q1 = np.percentile(data_clean, 25)
    q3 = np.percentile(data_clean, 75)
    iqr = q3 - q1
    
    # Mild outliers
    lower_mild = q1 - 1.5 * iqr
    upper_mild = q3 + 1.5 * iqr
    
    # Extreme outliers
    lower_extreme = q1 - 3 * iqr
    upper_extreme = q3 + 3 * iqr
    
    low_outliers = np.sum(data_clean < lower_mild)
    high_outliers = np.sum(data_clean > upper_mild)
    low_extremes = np.sum(data_clean < lower_extreme)
    high_extremes = np.sum(data_clean > upper_extreme)
    
    return low_outliers, high_outliers, low_extremes, high_extremes

def create_table1(df):
    """Create Table 1 exactly as in reference paper"""
    
    print("\nCalculating statistics for all indices...")
    
    results = []
    
    for index_name in INDICES:
        print(f"\nProcessing {index_name}...")
        
        # Get level data
        if index_name not in df.columns:
            print(f"  Warning: {index_name} not found")
            continue
        
        level_data = df[index_name].values
        level_data_clean = level_data[~np.isnan(level_data)]
        
        # Get log-return data
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found")
            continue
        
        returns_data = df[log_return_col].values
        returns_clean = returns_data[~np.isnan(returns_data)]
        
        # Statistics on LEVEL data (no asterisk)
        minimum = np.min(level_data_clean)
        maximum = np.max(level_data_clean)
        mean = np.mean(level_data_clean)
        std_dev = np.std(level_data_clean, ddof=1)
        coef_var = (std_dev / mean) * 100 if mean != 0 else np.nan
        
        # Statistics on LOG-RETURNS (with asterisk *)
        kurtosis = stats.kurtosis(returns_clean, fisher=False)  # Pearson's kurtosis
        skewness = stats.skew(returns_clean)
        jb_stat = jarque_bera_test(returns_clean)
        adf_stat = adf_test(returns_clean)
        gph_d = gph_test(returns_clean)
        bds_stat = bds_test_simple(returns_clean)
        
        low_out, high_out, low_ext, high_ext = count_outliers(returns_clean)
        
        result = {
            'Statistics': index_name,
            'Frequency': 'daily',
            'Minimum': minimum,
            'Maximum': maximum,
            'Mean': mean,
            'Std_deviation': std_dev,
            'Coef_variation': f"{coef_var:.2f}%" if not np.isnan(coef_var) else "N/A",
            'Kurtosis*': kurtosis,
            'Skewness*': skewness,
            'JB_test*': jb_stat,
            'ADF_test*': adf_stat,
            'GPH*_d': gph_d,
            'BDS_test*': bds_stat,
            'Low_outliers*': int(low_out),
            'High_outliers*': int(high_out),
            'Low_extremes*': int(low_ext),
            'High_extremes*': int(high_ext)
        }
        
        results.append(result)
        
        print(f"  ✓ Statistics calculated")
    
    df_table = pd.DataFrame(results)
    return df_table

def print_formatted_table(df_table):
    """Print table in reference paper format"""
    
    print("\n" + "="*180)
    print("Table 1")
    print("Statistics and tests. Estimates with asterisks are performed on log-return time series,")
    print("while the remaining ones are obtained from level data.")
    print("="*180)
    
    # Create formatted output
    header = f"{'Statistics':<20} {'Frequency':<12} {'Minimum':<12} {'Maximum':<12} {'Mean':<12} {'Std deviation':<15} {'Coef. variation':<15}"
    print(header)
    print("-" * 180)
    
    for _, row in df_table.iterrows():
        print(f"{row['Statistics']:<20} {row['Frequency']:<12} "
              f"{row['Minimum']:<12.2f} {row['Maximum']:<12.2f} "
              f"{row['Mean']:<12.2f} {row['Std_deviation']:<15.3f} "
              f"{row['Coef_variation']:<15}")
    
    print("\n" + "-" * 180)
    header2 = f"{'Statistics':<20} {'Kurtosis*':<12} {'Skewness*':<12} {'JB test*':<15} {'ADF test*':<12} {'GPH* (d)':<12} {'BDS test*':<12}"
    print(header2)
    print("-" * 180)
    
    for _, row in df_table.iterrows():
        jb_formatted = f"{row['JB_test*']:.2e}" if row['JB_test*'] > 1000 else f"{row['JB_test*']:.2f}"
        
        print(f"{row['Statistics']:<20} {row['Kurtosis*']:<12.5f} "
              f"{row['Skewness*']:<12.5f} {jb_formatted:<15} "
              f"{row['ADF_test*']:<12.4f} {row['GPH*_d']:<12.5f} "
              f"{row['BDS_test*']:<12.5f}")
    
    print("\n" + "-" * 180)
    header3 = f"{'Statistics':<20} {'Low outliers*':<15} {'High outliers*':<15} {'Low extremes*':<15} {'High extremes*':<15}"
    print(header3)
    print("-" * 180)
    
    for _, row in df_table.iterrows():
        print(f"{row['Statistics']:<20} {row['Low_outliers*']:<15} "
              f"{row['High_outliers*']:<15} {row['Low_extremes*']:<15} "
              f"{row['High_extremes*']:<15}")
    
    print("="*180)

def save_table_to_files(df_table):
    """Save table to CSV and formatted text"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save to CSV
    csv_filename = f'{OUTPUT_DIR}Table1_Statistics.csv'
    df_table.to_csv(csv_filename, index=False)
    print(f"\n✓ Saved to CSV: {csv_filename}")
    
    # Save to Excel
    try:
        excel_filename = f'{OUTPUT_DIR}Table1_Statistics.xlsx'
        df_table.to_excel(excel_filename, index=False, sheet_name='Table 1')
        print(f"✓ Saved to Excel: {excel_filename}")
    except:
        print("  (Excel save skipped - openpyxl not installed)")
    
    # Save formatted text
    txt_filename = f'{OUTPUT_DIR}Table1_Statistics_Formatted.txt'
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write("="*180 + "\n")
        f.write("Table 1\n")
        f.write("Statistics and tests. Estimates with asterisks are performed on log-return time series,\n")
        f.write("while the remaining ones are obtained from level data.\n")
        f.write("="*180 + "\n\n")
        f.write(df_table.to_string(index=False))
        f.write("\n" + "="*180 + "\n")
    
    print(f"✓ Saved formatted text: {txt_filename}")

def main():
    print("="*80)
    print("TABLE 1: STATISTICS AND TESTS (Reference Paper Format)")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Create Table 1
    df_table = create_table1(df)
    
    # Print formatted table
    print_formatted_table(df_table)
    
    # Save to files
    if SAVE_TABLE:
        save_table_to_files(df_table)
    
    print("\n" + "="*80)
    print("Table 1 generation complete!")
    print("="*80)

if __name__ == "__main__":
    main()
