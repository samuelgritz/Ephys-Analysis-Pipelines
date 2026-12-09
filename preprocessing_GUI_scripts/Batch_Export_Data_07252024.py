import numpy as np
import pandas as pd 
import os
import re
import sys
import argparse
from fnmatch import fnmatch
from pathlib import Path
import matplotlib.pyplot as plt

import igor2 as igor
from igor.packed import load as loadpxp
from igor.record.wave import WaveRecord

from Intracellular_analysis_functions_05032024 import load_NM_data_create_sweeps 

config_file_path = '/Users/samgritz/Desktop/Rutgers/Milstein_Lab/Code/Rutgers-Neuroscience-PhD/Ephys_Analysis/Updated_Code/Intracellular_Analysis/dataframe_defaults.yaml'

def get_directories():
    parser = argparse.ArgumentParser(description="Batch export Igor binary wave (.pxp) data to pandas pickles.")
    parser.add_argument("--myDir", type=str, help="Directory path containing patch experiment folders.")
    parser.add_argument("--save_dir", type=str, help="Directory path to save exported dataframes.")
    args, _ = parser.parse_known_args()

    myDir = args.myDir
    save_dir = args.save_dir

    if not myDir or not save_dir:
        try:
            import tkinter as tk
            from tkinter import simpledialog
            ROOT = tk.Tk()
            ROOT.withdraw()
            if not myDir:
                myDir = simpledialog.askstring("File Path", "Enter a directory Path (Please make sure no log0.pxp and backup.pxp files exist and that files end in index not date):")
            if not save_dir:
                save_dir = simpledialog.askstring("File Path", "Enter a directory Path to save the dataframes:")
        except Exception as e:
            print(f"GUI Dialog failed or unavailable: {e}")

    return myDir, save_dir


def find_folders_with_pattern_and_date(myDir, pattern):
    matching_folders = []
    date_pattern = r'\d{2}\d{2}\d{4}'  # Date pattern (MMDDYYYY)
    for path, subdirs, files in os.walk(myDir):
        for subdir in subdirs:
            if pattern in subdir:
                date_match = re.search(date_pattern, subdir)
                if date_match:
                    date = date_match.group()
                else:
                    date = "Date not found in folder name"
                matching_folders.append((os.path.join(path, subdir), date))
    return matching_folders


def batch_export():
    myDir, save_dir = get_directories()
    if not myDir or not save_dir:
        print("Error: Input directory (myDir) or save directory (save_dir) was not provided.")
        return

    pattern_top = "CA1_Patch"
    matching_folders_with_dates = find_folders_with_pattern_and_date(myDir, pattern_top)
    
    pxp_files = {}
    save_files = {}

    for folder, date in matching_folders_with_dates:
        folder_name = os.path.basename(folder)
        pxp_files[folder_name] = []
        save_files[folder_name] = []
        for path, subdirs, files in os.walk(folder):
            pxp_files[folder_name].append({})
            save_files[folder_name].append({})
            for subdir in subdirs:
                pxp_files[folder_name][0][subdir] = []
                save_files[folder_name][0][subdir] = []
                subdir_path = os.path.join(path, subdir)
                
                valid_pxp_files = []
                for fname in os.listdir(subdir_path):
                    # Filter out log files and backup files
                    if fname.endswith('.pxp') and 'backup' not in fname.lower() and 'log' not in fname.lower():
                        match = re.search(r'_(\d+)\.pxp$', fname)
                        if match:
                            idx = int(match.group(1))
                            full_p = os.path.join(subdir_path, fname)
                            valid_pxp_files.append((idx, full_p))
                        else:
                            print(f"Skipping file without numeric index pattern: {fname}")
                
                # Sort by numeric index
                valid_pxp_files.sort(key=lambda x: x[0])
                sorted_files = [v[1] for v in valid_pxp_files]
                pxp_files[folder_name][-1][subdir] = sorted_files

                master_df = pd.DataFrame()
                for file in pxp_files[folder_name][-1][subdir]:
                    try:
                        sweeps, stim_records, stim_commands, acquisition_metadata_dict, stimulus_metadata_dict, analysis_dict = load_NM_data_create_sweeps(file, yaml_file_path=config_file_path)
                        print(f"Loaded {file} with acquisition metadata: {acquisition_metadata_dict}")
                        for index, sweep in enumerate(sweeps):
                            if index == 0:
                                initial_global_wall_clock = acquisition_metadata_dict['global wall clock']
                            sweep_duration = acquisition_metadata_dict['samples per wave'] * acquisition_metadata_dict['dt'] / 1000  # seconds
                            inter_trial_delay = acquisition_metadata_dict['inter trial interval (ms)'] / 1000  # seconds
                            current_global_wall_clock = initial_global_wall_clock + index * (sweep_duration + inter_trial_delay)
                            dict_metadata = {}

                            try:
                                exp_match = re.search(r'_(\d+)\.pxp$', file)
                                dict_metadata['experiment_index'] = int(exp_match.group(1)) if exp_match else int(file[-7:-4])
                                dict_metadata['sweep_index'] = index
                                
                                cell_match = re.search(r'c(\d+)', os.path.basename(file))
                                dict_metadata['cell_number'] = f"c{cell_match.group(1)}" if cell_match else file[-10:-8]
                                dict_metadata['file_path'] = file
                                dict_metadata['stim_type'] = acquisition_metadata_dict['stim type']
                                dict_metadata['experiment_description'] = acquisition_metadata_dict['experiment description']
                                dict_metadata['date'] = acquisition_metadata_dict['date']
                                dict_metadata['dt'] = acquisition_metadata_dict['dt']
                                dict_metadata['acquisition_frequency'] = acquisition_metadata_dict['acquisition_frequency']
                                dict_metadata['sweep_duration'] = acquisition_metadata_dict['total recording window (ms)']
                                dict_metadata['total_experiment_time'] = acquisition_metadata_dict['total experiment time (s)']
                                dict_metadata['inter_trial_interval'] = acquisition_metadata_dict['inter trial interval (ms)']
                                dict_metadata['samples_per_wave'] = acquisition_metadata_dict['samples per wave']
                                dict_metadata['global_wall_clock'] = current_global_wall_clock
                                dict_metadata['experiment_start_time'] = acquisition_metadata_dict['experiment start time']
                                dict_metadata['experiment_end_time'] = acquisition_metadata_dict['experiment end time']
                                dict_metadata['sweep'] = sweep

                                if (acquisition_metadata_dict['stim type'] == 'Plateau_Stim') or (acquisition_metadata_dict['stim type'] == 'EPSP_stim'):
                                    if isinstance(stim_commands, list):
                                        if stim_commands is not None and stim_records is not None:
                                            dict_metadata['stim_record'] = stim_records
                                            dict_metadata['stim_command'] = stim_commands
                                        else:
                                            dict_metadata['stim_record'] = None
                                            dict_metadata['stim_command'] = None
                                    else:
                                        if stim_commands is not None and stim_records is not None:
                                            dict_metadata['stim_record'] = stim_records
                                            dict_metadata['stim_command'] = stim_commands
                                        else:
                                            dict_metadata['stim_record'] = None
                                            dict_metadata['stim_command'] = None
                                else:
                                    # Voltage clamp: channel B is the recorded membrane current, so it must be
                                    # kept per sweep even when there are fewer command waves than sweeps
                                    # (e.g. one command wave for 5 recorded sweeps). Index them independently.
                                    def _pick(waves, idx):
                                        if isinstance(waves, list):
                                            return waves[idx] if idx < len(waves) else None
                                        return waves

                                    this_record = _pick(stim_records, index)
                                    this_command = _pick(stim_commands, index)

                                    if acquisition_metadata_dict.get('clamp mode') == 'VC':
                                        dict_metadata['stim_record'] = this_record if this_record is not None and np.size(this_record) > 0 else None
                                        dict_metadata['stim_command'] = this_command if this_command is not None and np.size(this_command) > 0 else None
                                    # Current clamp: unchanged from the original behavior
                                    elif this_record is not None and this_command is not None and np.any(this_command) and np.any(this_record):
                                        dict_metadata['stim_record'] = this_record
                                        dict_metadata['stim_command'] = this_command
                                    else:
                                        dict_metadata['stim_record'] = None
                                        dict_metadata['stim_command'] = None

                                dict_metadata['clamp_mode'] = acquisition_metadata_dict.get('clamp mode')

                                dict_metadata['analysis_dict'] = analysis_dict
                                dict_metadata['stimulus_metadata_dict'] = stimulus_metadata_dict
                            except Exception as parse_err:
                                print(f'Error processing metadata for {file}, sweep {index}: {parse_err}')
                                continue
                            
                            this_df_row = pd.DataFrame([dict_metadata])
                            master_df = pd.concat([master_df, this_df_row], ignore_index=True)

                    except Exception as e:
                        print(f'Error with {file}: {e}')
                        continue  # Continue to the next file
                
                # Save the DataFrame to a pickle file
                os.makedirs(save_dir, exist_ok=True)
                out_path = os.path.join(save_dir, f'{folder_name}_{subdir}.pkl')
                save_files[folder_name][-1][subdir] = out_path
                master_df.to_pickle(out_path)
                print(f"Saved exported dataframe to {out_path} ({len(master_df)} sweeps)")


if __name__ == "__main__":
    batch_export()
