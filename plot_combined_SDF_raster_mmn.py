"""
Combined SDF + Raster Plot Generator for MMN Study
Generates 3-column figures:
- Column 1: 2 SDF panels (Location, Intensity)
- Column 2: 2 SDF panels (Frequency, Timing)
- Column 3: Raster plot spanning full height
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd
from pathlib import Path
import os
import pickle
from pymatreader import read_mat

# Import your existing functions
from MMN_funcs import (buildSdfDF_mmn, remove_sdf_outlier_trials,
                       sliding_window_perm_fdr, sliding_window_perm_raw,
                       cluster_permutation_1d, _draw_segments)
plt.rcParams['font.family'] = 'Liberation Sans'  # Best Arial alternative
#plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 'truetype'
plt.rcParams['xtick.labelsize'] = 6
plt.rcParams['ytick.labelsize'] = 6
plt.rcParams['font.size'] = 7
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 5


# ============= CONFIGURATION =============
# Session and subject configuration
MMNsessions = ['1','2','3']  # Which sessions to process
allIDs = {
    'Session1': ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08','P09', 'P10', 'P11', 'P12', 'P13'],  # De-identified IDs for TTG/AIns subjects
    'Session2': ['P02', 'P08'],
    'Session3': ['P06'],
}
MMNsessions = ['1','2']  # Which sessions to process
allIDs = {
    'Session1': ['P02','P06','P13'],  # De-identified IDs for TTG/AIns subjects
    'Session2': ['P02', 'P08'],
    'Session3': [],
}


# Unit selection - choose ONE method:
FILTER_BY_REGION = False  # Set to False to use manual list
target_plot_regions = ['HPC','Amy','TTG','AIns','PIns']  # Which regions to plot
manual_unit_list = ['P06_NSX98-1S1','P06_NSX98-1S1','P08_NSX87-3S2',
                    'P13_NSX65-1S1','P13_NSX68-1S1',
                    'P02_NSX72-1S1','P02_NSX72-S2',
                    'P02_NSX75-1S1','P02_NSX75-S2']  # Or specify exact units: ['P02_NSX72-1', ...]



# Analysis settings
sdf_norm = 'RA'  # block or RA or '' - controls HOW normalization is computed during SDF building
normPeriod = (-0.1, 0.45)
rDec = 10
minFRcrit = 0.5
outlier_threshold = 4#4
verbose = True
debug_trials = False  # Set to True to print detailed trial ordering information

# Three normalization-related variables:
# 1. sdf_norm: Controls normalization method during SDF building ('RA', 'block', or '')
# 2. sdf_pos2: Suffix for outlier removal (set below based on sdf_norm)
# 3. STATS_CFG['PLTsdfNorm']: Which SDF version to PLOT and ANALYZE (can differ from above)

# Statistical analysis settings
# Set stats_mode to 'nostats' to disable statistical testing
STATS_CFG = {
    'stats_mode': 'win_fdr',  # "cluster" | "win_fdr" | "win_raw" | "nostats"
    'PLTsdfNorm': '',  # Which SDF to plot/analyze: '' (raw), '_Norm', or '_NormRA'
                              # This is independent of sdf_norm (normalization method)
                              # and sdf_pos2 (outlier removal variable)
                              # Examples:
                              # - PLTsdfNorm='' : Plot/analyze raw spike density
                              # - PLTsdfNorm='_NormRA' : Plot/analyze RA-normalized
                              # - PLTsdfNorm='_Norm' : Plot/analyze block-normalized
    'outlier_handling': 'remove',  # How to handle outlier trials in raster:
                                   # 'remove': Don't display outlier trials at all
                                   # 'highlight': Show outliers with red shading
    'n_perm': 2000,           # permutations for any test
    'alpha_form': 0.10,       # cluster-forming alpha (liberal, for cluster mode)
    'min_len': 3,             # min contiguous samples (cluster mode)
    'win_ms': 25,             # sliding window width in ms
    'step_ms': 15,            # sliding window step in ms
    'test_alpha': 0.05,       # per-window test alpha (raw mode)
    'fdr_alpha': 0.05,        # FDR alpha across windows (fdr mode)
    'analysis_ms': (0, 500),  # overall analysis window (ms)
    'seed': 123,              # RNG seed for reproducibility
}

# Plotting settings
time_window = [-100, 500]  # ms for display
# Wiley guidelines: 80-180mm width, 300-600dpi
# Full/double column width: ~180mm = 7.1 inches (for 3-column layout)
figsize = (6.5, 2.5)  # Width x Height in inches 
dpi = 600  # Wiley recommends 300-600 dpi
save_format = ['png', 'svg', 'pdf']  # Output formats
y_buffer = 0.05  # Extra space for y-axis limits (5%)

# ============= PATHS =============

# Data path - set this to the location of the de-identified data
dataPath = Path('../Optimum1_ProcessedData')

# Output directory
output_dir = Path(f'Figures/CombinedFigures/Session{"".join(MMNsessions)}')
output_dir.mkdir(parents=True, exist_ok=True)

# Configure normalization
if sdf_norm == 'block':
    sdf_pos2 = '_Norm'
elif sdf_norm == 'RA':
    sdf_pos2 = '_NormRA'
else:
    sdf_pos2 = ''

# Brain regions
target_regions = {
    'HPC': ['HCzD', 'HCzI', 'HcaI', 'HCa', 'hkaI', 'hkaD', 'HkD', 'HkI', 'HipI', 
            'HCuI', 'HCpD', 'HCu', 'HcuD', 'HCpI', 'hquD', 'HIPI'],
    'Amy': ['AMD', 'Am', 'AmD', 'AMII', 'AMID', 'AI', 'AmI'],
    'AIns': ['InAnt'],
    'PIns': ['InPos'],
    'TTG': ['TTG', 'chan']
}

# ============= HELPER FUNCTIONS =============

def load_spike_times_for_unit(spkMAT, unit_idx):
    """Extract spike times and trials for a specific unit"""
    spike_data = spkMAT['spikeTrials']
    
    # Handle single vs multiple units
    if isinstance(spike_data.label, str):
        timesTrl = [spike_data.time]
        trials = [spike_data.trial]
    else:
        timesTrl = spike_data.time
        trials = spike_data.trial
    
    return {
        'times': timesTrl[unit_idx],
        'trials': trials[unit_idx]
    }


def get_color_scheme():
    """MMN color scheme for conditions"""
    category_colors = {
        'Standard': '#000000',
        'Location': ['#AED6F1', '#3498DB'],
        'Intensity': ['#F8C471', '#D35400'],
        'Frequency': ['#A9DFBF', '#239B56'],
        'Timing': ['#D7BDE2', '#8E44AD']
    }
    
    condition_colors = {
        'Std': category_colors['Standard'],
        'LocLeft': category_colors['Location'][0],
        'LocRight': category_colors['Location'][1],
        'intensityDown': category_colors['Intensity'][0],
        'intensityUp': category_colors['Intensity'][1],
        'Freq_450': category_colors['Frequency'][0],
        'Freq_550': category_colors['Frequency'][1],
        'Dur25': category_colors['Timing'][0],
        'Gap': category_colors['Timing'][1],
    }
    
    return condition_colors


def prepare_panel_configs(condition_colors):
    """Define the 4 panel configurations (without All deviants)"""
    return [
        {
            'title': 'Location (R/L)',
            'conditions': ['Std', 'LocRight', 'LocLeft'],
            'colors': [condition_colors['Std'], condition_colors['LocRight'],
                      condition_colors['LocLeft']],
            'labels': ['Standard', 'Right', 'Left']
        },
        {
            'title': 'Intensity (-/+)',
            'conditions': ['Std', 'intensityDown', 'intensityUp'],
            'colors': [condition_colors['Std'], condition_colors['intensityDown'],
                      condition_colors['intensityUp']],
            'labels': ['Standard', 'Down', 'Up']
        },
        {
            'title': 'Frequency (-50/+50 Hz)',
            'conditions': ['Std', 'Freq_450', 'Freq_550'],
            'colors': [condition_colors['Std'], condition_colors['Freq_450'],
                      condition_colors['Freq_550']],
            'labels': ['Standard', '450 Hz', '550 Hz']
        },
        {
            'title': 'Time (dur/gap)',
            'conditions': ['Std', 'Dur25', 'Gap'],
            'colors': [condition_colors['Std'], condition_colors['Dur25'],
                      condition_colors['Gap']],
            'labels': ['Standard', 'Duration', 'Gap']
        }
    ]


def select_condition_trials(df, condition):
    """Select trials for a given condition"""
    if condition == 'Std':
        return df[df['eventID'] == 'Std']
    elif condition == 'All_Deviants':
        return df[df['eventID'] != 'Std']
    else:
        return df[df['eventID'] == condition]


def _to_ms_int(time_array):
    """Convert time array to integer milliseconds"""
    return np.round(time_array * 1000).astype(int)


def _trials_by_time(df, sdf_col='SpikeDensity'):
    """Build trial Ã— time matrix from long-format dataframe"""
    if df.empty:
        return None, None
    
    # Pivot to get trial Ã— time matrix
    pivot = df.pivot_table(values=sdf_col, index='trlNum', columns='time', aggfunc='first')
    
    if pivot.empty:
        return None, None
    
    X = pivot.values
    t = pivot.columns.values
    
    return X, t


def _align_trial_mats(std_df, dev_df, sdf_col, analysis_ms):
    """Build trialÃ—time matrices for Std and Dev, align to common time base within analysis_ms (ms)."""
    Xs, tS = _trials_by_time(std_df[['trlNum', 'time', sdf_col]], sdf_col=sdf_col)
    Xd, tD = _trials_by_time(dev_df[['trlNum', 'time', sdf_col]], sdf_col=sdf_col)
    
    if Xs is None or Xd is None:
        return None, None, None
    
    tS_ms = _to_ms_int(tS)
    tD_ms = _to_ms_int(tD)
    
    lo, hi = analysis_ms
    # analysis grid is intersection of times within [lo,hi]
    common = np.intersect1d(
        np.arange(lo, hi+1, 1, dtype=int),
        np.intersect1d(tS_ms, tD_ms)
    )
    if common.size < 3:
        return None, None, None
    
    Xs_al = Xs[:, np.isin(tS_ms, common)]
    Xd_al = Xd[:, np.isin(tD_ms, common)]
    return Xs_al, Xd_al, common


def compute_significance_segments(std_data, dev_data, sdf_col, stats_cfg):
    """
    Compute significance segments for Std vs Dev comparison.
    
    Parameters:
    -----------
    std_data : DataFrame
        Standard trials data
    dev_data : DataFrame
        Deviant trials data
    sdf_col : str
        Column name for spike density
    stats_cfg : dict
        Statistical configuration
        
    Returns:
    --------
    list of tuples
        Significance segments as (start_ms, end_ms) pairs
    """
    if stats_cfg['stats_mode'] == 'nostats':
        return []
    
    # Align trial matrices
    Xs_al, Xd_al, common = _align_trial_mats(
        std_data, dev_data, sdf_col=sdf_col, 
        analysis_ms=stats_cfg['analysis_ms']
    )
    
    if Xs_al is None:
        return []
    
    # Compute significance based on mode
    mode = stats_cfg['stats_mode']
    segs = []
    
    try:
        if mode == 'cluster':
            sig_clusters, _ = cluster_permutation_1d(
                X_std=Xs_al, X_dev=Xd_al,
                n_perm=stats_cfg['n_perm'],
                alpha_form=stats_cfg['alpha_form'],
                min_len=stats_cfg['min_len'],
                seed=stats_cfg['seed'],
            )
            segs = [(int(common[s]), int(common[e])) for (s, e, _pc) in sig_clusters]
            
        elif mode == 'win_fdr':
            segs = sliding_window_perm_fdr(
                X_std=Xs_al, X_dev=Xd_al, time_ms=common,
                win_ms=stats_cfg['win_ms'], step_ms=stats_cfg['step_ms'],
                n_perm=stats_cfg['n_perm'], test_alpha=stats_cfg['test_alpha'],
                fdr_alpha=stats_cfg['fdr_alpha'], seed=stats_cfg['seed']
            )
            
        elif mode == 'win_raw':
            segs = sliding_window_perm_raw(
                X_std=Xs_al, X_dev=Xd_al, time_ms=common,
                win_ms=stats_cfg['win_ms'], step_ms=stats_cfg['step_ms'],
                n_perm=stats_cfg['n_perm'], test_alpha=stats_cfg['test_alpha'], 
                seed=stats_cfg['seed']
            )
    except Exception as e:
        print(f"    Warning: Statistical test failed - {e}")
        return []
    
    return segs


def plot_combined_unit(unit_label, sdf_data, spike_times, spike_trials,
                       trial_info, outlier_trials=None, stats_cfg=None, debug=False):
    """
    Generate combined SDF+raster figure for one unit (3-column layout)
    Column 1: Location and Intensity SDFs (2 rows)
    Column 2: Frequency and Timing SDFs (2 rows)
    Column 3: Unified raster panel (spans full height)

    Parameters:
    -----------
    unit_label : str
    sdf_data : DataFrame with SDF data for this unit
    spike_times : array of spike times
    spike_trials : array of trial numbers for each spike
    trial_info : DataFrame with trial metadata
    outlier_trials : list of trial numbers to mark as outliers
    stats_cfg : dict, optional
        Statistical analysis configuration
    debug : bool, optional
        Print debug information about trial ordering
    """
    
    # Use global STATS_CFG if not provided
    if stats_cfg is None:
        stats_cfg = STATS_CFG
    
    # Get metadata
    brain_region = sdf_data['BrainRegion'].iloc[0]
    is_su = sdf_data['SU'].iloc[0]
    su_type = "SU" if is_su else "MU"
    
    # Setup colors and panels
    condition_colors = get_color_scheme()
    panel_configs = prepare_panel_configs(condition_colors)
    
    # Determine which SDF column to use for plotting and stats
    # This can be different from the column used for outlier removal (sdf_pos2)
    sdf_col = f'SpikeDensity{stats_cfg["PLTsdfNorm"]}'
    
    # Verify the column exists
    if sdf_col not in sdf_data.columns:
        available = [col for col in sdf_data.columns if col.startswith('SpikeDensity')]
        raise ValueError(f"SDF column '{sdf_col}' not found. Available: {available}")
    
    # ===== CALCULATE GLOBAL Y-LIMITS FOR SDFs =====
    all_means, all_sems = [], []
    for cfg in panel_configs:
        for cond in cfg['conditions']:
            cond_data = select_condition_trials(sdf_data, cond)
            if not cond_data.empty:
                grouped = cond_data.groupby('time')[sdf_col].agg(['mean', 'sem'])
                all_means.extend(grouped['mean'].values)
                all_sems.extend(grouped['sem'].fillna(0).values)
    
    if all_means:
        y_min = min(all_means) - max(all_sems)
        y_max = max(all_means) + max(all_sems)
        y_range = y_max - y_min if y_max > y_min else 1.0
        y_limits = [y_min - y_buffer * y_range, y_max + y_buffer * y_range]
    else:
        y_limits = [0, 1]
    
    # ===== CREATE FIGURE WITH GRIDSPEC =====
    fig = plt.figure(figsize=figsize)

    # Outer grid: 2 columns [Raster | SDF area]
    gs_main = fig.add_gridspec(1, 2, width_ratios=[1.5, 2.2], wspace=0.3,
                               left=0.08, right=0.97, top=0.90, bottom=0.15)

    # Raster column (left)
    ax_raster = fig.add_subplot(gs_main[0, 0])

    # Inner grid for SDF area: 2 columns (Location/Intensity | Frequency/Timing)
    gs_sdfs = gs_main[0, 1].subgridspec(1, 2, wspace=0.08)

    # Left SDF column: 2 rows
    gs_left = gs_sdfs[0, 0].subgridspec(2, 1, hspace=0.15)

    # Middle SDF column: 2 rows
    gs_middle = gs_sdfs[0, 1].subgridspec(2, 1, hspace=0.15)

    # ===== SDF PANELS: DISTRIBUTE ACROSS LEFT AND MIDDLE COLUMNS =====
    sdf_axes = []
    for row_idx, cfg in enumerate(panel_configs):
        # Determine which grid to use: first 2 panels in left, next 2 in middle
        if row_idx < 2:
            # Left column (Location, Intensity)
            ax_sdf = fig.add_subplot(gs_left[row_idx, 0])
        else:
            # Middle column (Frequency, Timing)
            ax_sdf = fig.add_subplot(gs_middle[row_idx - 2, 0])

        sdf_axes.append(ax_sdf)

        # Plot each condition
        for cond, color, label in zip(cfg['conditions'], cfg['colors'], cfg['labels']):
            cond_data = select_condition_trials(sdf_data, cond)

            if not cond_data.empty:
                # Group by time and compute mean/SEM
                grouped = cond_data.groupby('time')[sdf_col].agg(['mean', 'sem'])
                time_ms = grouped.index.values * 1000  # Convert to ms
                mean_fr = grouped['mean'].values
                sem_fr = grouped['sem'].fillna(0).values

                # Plot line and shaded error
                ax_sdf.plot(time_ms, mean_fr, color=color, linewidth=1.0, label=label)
                ax_sdf.fill_between(time_ms, mean_fr - sem_fr, mean_fr + sem_fr,
                                   color=color, alpha=0.25, linewidth=0)

        # Formatting
        ax_sdf.axvline(x=0, linestyle='--', color='r', alpha=0.7, linewidth=0.8)
        ax_sdf.axvline(x=500, linestyle='--', color='gray', alpha=0.5, linewidth=0.6)
        ax_sdf.axvline(x=-500, linestyle='--', color='gray', alpha=0.5, linewidth=0.6)
        ax_sdf.set_xlim(time_window)
        ax_sdf.set_ylim(y_limits)

        # Y-axis label reflects normalization status
        if stats_cfg['PLTsdfNorm'] == '':
            ylabel = 'spikes/s'
        else:
            ylabel = 'norm. spikes/s'
        if row_idx < 2:
            ax_sdf.set_ylabel(ylabel)
        else:
            ax_sdf.set_yticks([])
        ax_sdf.spines[['right', 'top', 'bottom']].set_visible(False)
        if row_idx in [2, 3]:
            ax_sdf.spines['left'].set_visible(False)
        # ===== STATISTICAL SIGNIFICANCE =====
        if stats_cfg['stats_mode'] != 'nostats':
            # Get standard trials
            std_trials = select_condition_trials(sdf_data, 'Std')

            # Test each deviant in this panel (up to 2)
            devs = [c for c in cfg['conditions'] if c != 'Std']
            devs = devs[:2]  # Max 2 deviants per panel

            for di, dev_cond in enumerate(devs):
                dev_trials = select_condition_trials(sdf_data, dev_cond)

                if not dev_trials.empty and not std_trials.empty:
                    # Compute significance segments
                    segs = compute_significance_segments(
                        std_trials, dev_trials, sdf_col, stats_cfg
                    )

                    # Draw segments
                    if segs:
                        yloc = 'top' if di == 0 else 'bottom'
                        dev_color = cfg['colors'][cfg['conditions'].index(dev_cond)]
                        _draw_segments(ax_sdf, segs, yloc=yloc, color=dev_color, lw=2.5)

        # Remove x-axis from all SDF panels
        ax_sdf.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

    # ===== TIME SCALE BAR FOR SDF PANELS =====
    scale_bar_ms = 200
    sb_ax = sdf_axes[1]  # Bottom-left SDF panel (Intensity)
    sb_x1 = time_window[1] - 20   # 480 ms
    sb_x0 = sb_x1 - scale_bar_ms  # 280 ms
    xform = sb_ax.get_xaxis_transform()
    sb_ax.plot([sb_x0, sb_x1], [-0.08, -0.08], 'k-', linewidth=1.5,
               transform=xform, clip_on=False, solid_capstyle='butt')
    sb_ax.text((sb_x0 + sb_x1) / 2, -0.16, f'{scale_bar_ms} ms',
               ha='center', va='top', fontsize=6, transform=xform)

    # ===== LEFT SIDE: ONE UNIFIED RASTER =====
    
    # Define all conditions for ordering
    # Bottom to top: Standard, then deviants (Location, Intensity, Frequency, Time)
    # This matches SDF panel order but with Standard at bottom
    all_conditions = [
        ('Std', condition_colors['Std'], 'Standard'),
        ('LocLeft', condition_colors['LocLeft'], 'Location Left'),
        ('LocRight', condition_colors['LocRight'], 'Location Right'),
        ('intensityDown', condition_colors['intensityDown'], 'Intensity Down'),
        ('intensityUp', condition_colors['intensityUp'], 'Intensity Up'),
        ('Freq_450', condition_colors['Freq_450'], 'Frequency 450'),
        ('Freq_550', condition_colors['Freq_550'], 'Frequency 550'),
        ('Dur25', condition_colors['Dur25'], 'Duration 25ms'),
        ('Gap', condition_colors['Gap'], 'Gap')
    ]
    
    # Organize trials by condition
    # IMPORTANT: We need to track both trlNum (for condition selection) 
    # and sequential index (for spike lookup)
    trial_order = []  # Will store tuples of (trlNum, sequential_index)
    current_y = 0
    band_positions = []
    
    if debug:
        print(f"\n  [DEBUG] Trial ordering for {unit_label}:")
        print(f"  Total trials in trial_info: {len(trial_info)}")
        unique_spike_trials = np.unique(spike_trials)
        print(f"  Unique trials in spike data: {len(unique_spike_trials)} (range: {unique_spike_trials.min()}-{unique_spike_trials.max()})")
        print(f"  (Note: Spike data uses sequential indices 1,2,3,...)")
        print(f"  (Note: Trials within each condition are sorted chronologically;")
        print(f"   earlier trials appear lower, later trials appear higher)")
        if outlier_trials is not None:
            print(f"  Outlier trials ({stats_cfg['outlier_handling']}): {len(outlier_trials)} trials")
        print(f"\n  Condition layout (Y-axis):")
    
    for cond, color, label in all_conditions:
        # Get trial info for this condition
        cond_df = select_condition_trials(trial_info, cond)
        
        if len(cond_df) == 0:
            continue
            
        # Get both trlNum and the sequential index (row position + 1 for 1-indexing)
        cond_trial_data = [(row['trlNum'], idx + 1) 
                          for idx, row in cond_df.iterrows()]
        
        # Sort by trlNum (chronological order)
        cond_trial_data.sort(key=lambda x: x[0])
        
        if debug and len(cond_trial_data) > 0:
            trlNums = [t[0] for t in cond_trial_data]
            seq_idxs = [t[1] for t in cond_trial_data]
            print(f"  Y={current_y:4d}-{current_y+len(cond_trial_data):4d}: {label:20s} ({len(cond_trial_data):4d} trials, trlNum range: {min(trlNums):4d}-{max(trlNums):4d})")
            if len(cond_trial_data) <= 5:
                print(f"     trlNum: {trlNums}")
                print(f"     seqIdx: {seq_idxs}")
            else:
                print(f"     First 3 - trlNum: {trlNums[:3]}, seqIdx: {seq_idxs[:3]}")
                print(f"     Last 3  - trlNum: {trlNums[-3:]}, seqIdx: {seq_idxs[-3:]}")
        
        # Handle outliers based on config
        if outlier_trials is not None and stats_cfg['outlier_handling'] == 'remove':
            n_before = len(cond_trial_data)
            cond_trial_data = [(trlNum, seqIdx) for trlNum, seqIdx in cond_trial_data 
                             if trlNum not in outlier_trials]
            if debug and n_before != len(cond_trial_data):
                print(f"    -> After outlier removal: {len(cond_trial_data)} trials")
        
        if len(cond_trial_data) > 0:
            trial_order.extend(cond_trial_data)
            
            # Add colored horizontal band
            ax_raster.axhspan(current_y, current_y + len(cond_trial_data),
                            color=color, alpha=0.15, linewidth=0)
            
            # Store band midpoint for label
            band_positions.append((current_y + len(cond_trial_data)/2, color, label))
            current_y += len(cond_trial_data)
    
    if debug:
        print(f"\n  Total trials plotted: {len(trial_order)}")
        print(f"  Y-axis will span: 0 to {len(trial_order)}")
        if len(trial_order) > 0:
            print(f"  First 5 plotted - trlNum: {[t[0] for t in trial_order[:5]]}, seqIdx: {[t[1] for t in trial_order[:5]]}")
            print(f"  Last 5 plotted  - trlNum: {[t[0] for t in trial_order[-5:]]}, seqIdx: {[t[1] for t in trial_order[-5:]]}")
        # Check for any issues
        seq_indices = [t[1] for t in trial_order]
        n_with_spikes = sum([1 for idx in seq_indices if np.any(spike_trials == idx)])
        print(f"  Trials with spikes: {n_with_spikes}/{len(trial_order)} ({100*n_with_spikes/len(trial_order):.1f}%)\n")
    
    # Plot all spikes - USE SEQUENTIAL INDICES
    events = []
    for trlNum, seq_idx in trial_order:
        trial_spikes = spike_times[spike_trials == seq_idx] * 1000  # Convert to ms
        events.append(trial_spikes)
    
    if events:
        ax_raster.eventplot(events,
                          lineoffsets=np.arange(len(trial_order)),
                          linelengths=2.4,  # Increased for better visibility
                          linewidths=0.6,   # Increased for better visibility
                          colors='black',
                          alpha=0.9)
    
    # Mark outliers with red shading if 'highlight' mode
    if outlier_trials is not None and stats_cfg['outlier_handling'] == 'highlight':
        for trlNum_outlier in outlier_trials:
            # Find this trlNum in trial_order
            matching_indices = [i for i, (trlNum, seq_idx) in enumerate(trial_order) if trlNum == trlNum_outlier]
            for idx in matching_indices:
                ax_raster.axhspan(idx - 0.4, idx + 0.4, 
                                color='red', alpha=0.2, linewidth=0)
    
    # Formatting - USE MILLISECONDS
    ax_raster.axvline(x=0, linestyle='--', color='r', alpha=0.7, linewidth=0.8)
    ax_raster.axvline(x=500, linestyle='--', color='gray', alpha=0.5, linewidth=0.6)
    ax_raster.axvline(x=-500, linestyle='--', color='gray', alpha=0.5, linewidth=0.6)
    ax_raster.set_xlim(time_window)  # Already in ms
    ax_raster.set_ylim([0, len(trial_order)])
    ax_raster.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, integer=True))
    ax_raster.set_xlabel('Time (ms)')
    ax_raster.set_ylabel('Trial Number')
    ax_raster.tick_params(axis='both', which='major')
    ax_raster.spines[['right', 'top']].set_visible(False)
    
    # Overall title
    fig.suptitle(f'{unit_label}: {su_type}, {brain_region}', 
                fontsize=9, fontweight='bold')
    
    return fig


# ============= MAIN EXECUTION =============

if __name__ == '__main__':
    
    print("="*60)
    print("Combined SDF+Raster Plot Generation")
    print("="*60)
    
    # Storage for unit metadata
    units_to_plot = []
    
    # Process each session and subject
    for selMMNSession in MMNsessions:
        
        for subj in allIDs[f'Session{selMMNSession}']:
            if verbose:
                print(f"\nProcessing subject: {subj}")
            
            # Load files
            sdfFN = dataPath / f'Session{selMMNSession}' / 'SDFs' / f'{subj}_analysis.mat'
            FRtab_FN = dataPath / f'Session{selMMNSession}' / 'FRTabs' / f'{subj}_FRtable'
            
            try:
                sdfMAT = read_mat(str(sdfFN))
                spkMAT = loadmat(f'{FRtab_FN}.mat', struct_as_record=False, squeeze_me=True)
                DF_FR = pd.read_csv(f'{FRtab_FN}.csv')
                
                # Process FR dataframe
                DF_FR['UniqueLabel'] = DF_FR['ID'] + '_' + DF_FR['UnitLabel']
                bool_columns = ['SU', 'Standard', 'Deviant', 'LocDeviant', 'FreqDeviant', 
                              'TimeDeviant', 'IntensityDeviant', 'habituation']
                DF_FR[bool_columns] = DF_FR[bool_columns].astype(bool)
                
                # Map brain regions
                for targReg in target_regions:
                    DF_FR.loc[DF_FR['BrainRegion'].isin(target_regions[targReg]), 'Bregion'] = targReg
                
                # Add nsEvents
                spkMAT['nsEventsALL'] = sdfMAT['nsEventsALL'].copy()
                
            except Exception as e:
                print(f"  Error loading data for {subj}: {e}")
                continue
            
            # Extract unit information
            unitLabels = spkMAT['ALLspikes'].label
            unitBreg = spkMAT['ALLspikesInfo'].Bregion
            unitisSUAs = spkMAT['ALLspikesInfo'].isSUA
            meanFRs = spkMAT['ALLspikesInfo'].meanFR
            
            # Handle single unit case
            if isinstance(unitLabels, str):
                unitLabels = [unitLabels]
                unitBreg = np.array([unitBreg])
                unitisSUAs = [unitisSUAs]
                meanFRs = np.array([meanFRs])
            
            # Map brain regions for units
            for targReg in target_regions:
                unitBreg[np.isin(unitBreg, target_regions[targReg])] = targReg
            
            # Get trial info
            trlInfoTemp = DF_FR.loc[DF_FR.UnitLabel == unitLabels[0]].copy()
            
            # Check consistency
            if trlInfoTemp.shape[0] != sdfMAT['sdf']['trial'].shape[0]:
                print(f'  {subj}: Inconsistent trial numbers')
                continue
            
            if sdfMAT['sdf']['label'] != spkMAT['ALLspikes'].label.tolist():
                print(f'  {subj}: SDF and ALLspikes labels do not match')
                continue
            
            # Skip if all units below threshold
            if np.all(meanFRs <= minFRcrit):
                print(f'  {subj}: All units below minimum FR')
                continue
            
            
            # Build SDF DataFrame
            try:
                DF_subj = buildSdfDF_mmn(
                    sdfMAT, spkMAT['ALLspikesInfo'], subj, trlInfoTemp,
                    target_regions=target_regions, r=rDec, minFR=minFRcrit,
                    normBy=sdf_norm, normPeriod=normPeriod, sessionStr=selMMNSession
                )
                
                DF_subj = DF_subj.reset_index()  # Make BrainRegion a column
                DF_subj = DF_subj.dropna(subset=['SpikeDensity'])
                
                if DF_subj.empty:
                    print(f"  No valid units for {subj}")
                    continue
                
                # Remove outliers
                if outlier_threshold:
                    DF_subj, outlier_info = remove_sdf_outlier_trials(
                        DF_subj,
                        epoch=(-0.45, 0.45),
                        iqr_multiplier=outlier_threshold,
                        sdfStr=f'SpikeDensity{sdf_pos2}',
                        verbose=verbose
                    )
                else:
                    outlier_info = None
                
                # Filter units to plot
                unique_units = DF_subj['UniqueLabel'].unique()

                # Build mapping from raw label → original index in spkMAT arrays.
                # unique_units labels have format "{subj}_{rawLabel}S{session}",
                # but spkMAT arrays include ALL units (before minFR filtering), so
                # enumerate(unique_units) would give wrong indices for filtered sets.
                raw_label_to_orig_idx = {lbl: i for i, lbl in enumerate(unitLabels)}

                for unit_label in unique_units:

                    # Strip "{subj}_" prefix and "S{session}" suffix to get raw label
                    raw_label = unit_label.replace(f'{subj}_', '', 1)
                    sess_suffix = f'S{selMMNSession}'
                    if raw_label.endswith(sess_suffix):
                        raw_label = raw_label[:-len(sess_suffix)]

                    if raw_label not in raw_label_to_orig_idx:
                        print(f"  Warning: {unit_label} (raw: {raw_label}) not found in spkMAT labels, skipping")
                        continue
                    orig_idx = raw_label_to_orig_idx[raw_label]

                    # Check if we should plot this unit
                    unit_region = unitBreg[orig_idx]
                    unit_fr = meanFRs[orig_idx]
                    
                    should_plot = False
                    
                    if FILTER_BY_REGION:
                        if unit_region in target_plot_regions and unit_fr >= minFRcrit:
                            should_plot = True
                    elif unit_label in manual_unit_list:
                        should_plot = True
                    
                    if not should_plot:
                        continue
                    
                    if verbose:
                        print(f"  Plotting unit: {unit_label} ({unit_region}, {unit_fr:.2f} Hz)")
                        sdf_version = 'raw' if STATS_CFG['PLTsdfNorm'] == '' else f"normalized{STATS_CFG['PLTsdfNorm']}"
                        print(f"    SDF version: {sdf_version}")
                        if STATS_CFG['stats_mode'] != 'nostats':
                            print(f"    Statistics: {STATS_CFG['stats_mode']} mode")
                    
                    # Get data for this unit
                    unit_sdf_data = DF_subj[DF_subj['UniqueLabel'] == unit_label].copy()
                    unit_spike_data = load_spike_times_for_unit(spkMAT, orig_idx)
                    
                    # Get outlier trials for this unit
                    unit_outliers = None
                    if outlier_info and unit_label in outlier_info['unit_labels']:
                        idx = outlier_info['unit_labels'].index(unit_label)
                        unit_outliers = outlier_info['outlier_trials'][idx]
                    
                    # Generate figure
                    fig = plot_combined_unit(
                        unit_label=unit_label,
                        sdf_data=unit_sdf_data,
                        spike_times=unit_spike_data['times'],
                        spike_trials=unit_spike_data['trials'],
                        trial_info=trlInfoTemp,
                        outlier_trials=unit_outliers,
                        stats_cfg=STATS_CFG,
                        debug=debug_trials
                    )
                    
                    # Save figure
                    sdf_suffix = 'raw' if STATS_CFG['PLTsdfNorm'] == '' else STATS_CFG['PLTsdfNorm'].replace('_', '')
                    for fmt in save_format:
                        save_path = output_dir / f'{unit_label}_combined_{sdf_suffix}.{fmt}'
                        fig.savefig(save_path, dpi=dpi if fmt == 'png' else None,
                                   bbox_inches='tight')
                    
                    print(f"    Saved: {output_dir / unit_label}_combined_{sdf_suffix}.*")
                    plt.close(fig)
                
            except Exception as e:
                print(f"  Error processing {subj}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*60)
    print("Processing complete!")
    print(f"Output saved to: {output_dir}")
    print("="*60)