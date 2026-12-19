# Spatial inference using FSL smoothness estimation and cluster correction. Residual images,
# degrees of freedom, and masks must belong to the same fitted group contrast.


import os
import sys
import subprocess
import pandas as pd
import re
import numpy as np
from first_level import *
from fmri_datautils import *


FSL_BIN_DIR = '/central/software/fsl/6.0.5/bin/'


def execute_bash_command(command, capture_output=False, print_errors=True):
    """
    Execute a bash command.
    
    Parameters:
    -----------
    command : str
        Command to execute
    capture_output : bool
        If True, capture and return stdout/stderr. If False, just execute.
    print_errors : bool
        If True, print stderr when command fails
    
    Returns:
    --------
    If capture_output=True: (returncode, stdout, stderr)
    If capture_output=False: returncode
    """
    if capture_output:
        process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        process.wait()
        if process.returncode != 0 and print_errors:
            print(f"ERROR: Command failed with return code {process.returncode}")
            print(f"Command: {command}")
            if stderr:
                print(f"stderr:\n{stderr}")
            if stdout:
                print(f"stdout:\n{stdout}")
        return process.returncode, stdout, stderr
    else:

        process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        process.wait()
        if process.returncode != 0 and print_errors:
            print(f"ERROR: Command failed with return code {process.returncode}")
            print(f"Command: {command}")
            if stderr:
                print(f"stderr:\n{stderr}")
            if stdout:
                print(f"stdout:\n{stdout}")
        return process.returncode


def run_smoothest(residuals_file, dof, mask_file=None, mask_img=None):
    """
    Run FSL smoothest on residual images to estimate smoothness.
    
    Parameters:
    -----------
    residuals_file : str
        Path to 4D residual image file
    dof : int
        Degrees of freedom
    mask_file : str, optional
        Path to mask file. If provided, this takes precedence over mask_img.
    mask_img : nilearn image, optional
        Mask image object. Will be saved to a temporary file and resampled to match residuals.
        If both mask_file and mask_img are None, creates a mask from the residuals using fslmaths.
    
    Returns:
    --------
    tuple : (dlh, volume)
        dlh : float
            DLH value (smoothness estimate) to use with cluster command
        volume : int
            VOLUME value (search volume in voxels) to use with cluster command
    """
    import tempfile
    from nilearn import image
    
    temp_mask_file = None
    mask_file_path = mask_file
    

    if mask_img is not None and mask_file is None:

        residuals_img = image.load_img(residuals_file)

        mask_resampled = image.resample_to_img(mask_img, residuals_img, interpolation='nearest')
        

        temp_mask_file = tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False)
        temp_mask_file.close()
        mask_file_path = temp_mask_file.name
        mask_resampled.to_filename(mask_file_path)
    

    elif mask_file_path is None:

        temp_mask_file = tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False)
        temp_mask_file.close()
        mask_file_path = temp_mask_file.name
        

        mask_command = FSL_BIN_DIR + f'fslmaths {residuals_file} -Tmax -abs -bin {mask_file_path}'
        print(f"Creating mask from residuals: {mask_command}")
        returncode = execute_bash_command(mask_command, print_errors=True)
        if returncode != 0:
            print(f"ERROR: Failed to create mask from residuals")

            if temp_mask_file:
                try:
                    os.unlink(temp_mask_file.name)
                except:
                    pass
            return (1.65, 1455055)
    
    smoothest_command = FSL_BIN_DIR + 'smoothest -d ' + str(dof) + ' -r ' + residuals_file + ' -m ' + mask_file_path
    
    returncode, stdout, stderr = execute_bash_command(smoothest_command, capture_output=True)
    

    if temp_mask_file:
        try:
            os.unlink(temp_mask_file.name)
        except:
            pass
    
    if returncode != 0:
        print(f"Warning: smoothest command failed with return code {returncode}")
        print(f"stderr: {stderr}")
        print(f"stdout: {stdout}")

        return (1.65, 1455055)
    

    output_text = stdout + stderr
    
    dlh = None
    volume = None
    

    dlh_match = re.search(r'DLH\s+([\d.]+)', output_text, re.IGNORECASE)
    if dlh_match:
        dlh = float(dlh_match.group(1))
    else:

        dlh_match = re.search(r'DLH\s*=\s*([\d.]+)', output_text, re.IGNORECASE)
        if dlh_match:
            dlh = float(dlh_match.group(1))
        else:

            for line in output_text.split('\n'):
                if 'DLH' in line.upper():
                    numbers = re.findall(r'[\d.]+', line)
                    if numbers:
                        try:
                            dlh = float(numbers[0])
                            break
                        except ValueError:
                            continue
    

    volume_match = re.search(r'VOLUME\s+([\d.]+)', output_text, re.IGNORECASE)
    if volume_match:
        volume = int(float(volume_match.group(1)))
    else:

        volume_match = re.search(r'VOLUME\s*=\s*([\d.]+)', output_text, re.IGNORECASE)
        if volume_match:
            volume = int(float(volume_match.group(1)))
        else:

            for line in output_text.split('\n'):
                if 'VOLUME' in line.upper():
                    numbers = re.findall(r'[\d.]+', line)
                    if numbers:
                        try:
                            volume = int(float(numbers[0]))
                            break
                        except ValueError:
                            continue
    
    if dlh is not None:
        print(f"Smoothest DLH value: {dlh}")
    else:
        print(f"Warning: Could not parse DLH from smoothest output")
    
    if volume is not None:
        print(f"Smoothest VOLUME value: {volume}")
    else:
        print(f"Warning: Could not parse VOLUME from smoothest output")
        volume = 1455055
    
    if dlh is None:
        print(f"Warning: Could not parse DLH from smoothest output:")
        print(f"stdout: {stdout}")
        print(f"stderr: {stderr}")

        return (1.65, volume if volume is not None else 1455055)
    
    return (dlh, volume if volume is not None else 1455055)


class ClusterCorrection:
    def __init__(self, event, contrast_name, group=True):
        self.event = event
        self.contrast_name = contrast_name
        self.group = group

    def cluster_correct_zmap(self, residuals_file=None, dof=None, mask_img=None, volume=1455055):
        """
        Run cluster correction on z-map using smoothest estimates from residuals.
        
        Parameters:
        -----------
        residuals_file : str, optional
            Path to 4D residual image file. If None, uses default DLH value.
        dof : int, optional
            Degrees of freedom for smoothest. If None, uses default DLH value.
        mask_img : nilearn image, optional
            Mask image to use for smoothest. If None, creates mask from residuals.
        volume : int
            Search volume in voxels (default: 1455055)
        """
        if self.group:
            out_dir = FMRI_OUTPUTS + self.event + "/group/" + self.contrast_name + "/"
            z_map_filename = out_dir + 'group_contrast_map.nii.gz'
            corr_z_map_filename = out_dir + 'group_z_map_cluster_corrected.nii.gz'
            corr_z_map_filename_n = out_dir + 'group_z_map_cluster_corrected_neg.nii.gz'
            cluster_index_filename = out_dir + 'group_cluster_index.nii.gz'
            cluster_peaks_filename = out_dir + 'group_cluster_peaks.txt'
            cluster_index_filename_n = out_dir + 'group_cluster_index_n.nii.gz'
            cluster_peaks_filename_n = out_dir + 'group_cluster_peaks_n.txt'
        else:
            pass


        if residuals_file and dof is not None:
            dlh, smoothest_volume = run_smoothest(residuals_file, dof, mask_img=mask_img)

            volume = smoothest_volume if smoothest_volume is not None else volume
        else:

            dlh = 1.65
            print(f"Using default DLH value: {dlh}")
            print(f"Using volume: {volume}")


        cluster_command = FSL_BIN_DIR + 'cluster -i ' + z_map_filename + \
                          ' -t 3.0 --oindex=' + cluster_index_filename + ' --olmax=' + \
                          cluster_peaks_filename + ' --othresh=' + corr_z_map_filename + \
                          ' -p 0.05 -d ' + str(dlh) + ' --volume=' + str(volume) + ' --mm > ' + out_dir + 'cluster_log.txt 2>&1'
        print(f"Running cluster correction (positive clusters) with DLH={dlh}, VOLUME={volume}")
        returncode = execute_bash_command(cluster_command, print_errors=True)
        if returncode != 0:
            print(f"ERROR: Cluster correction for positive clusters failed!")

            log_file = out_dir + 'cluster_log.txt'
            if os.path.exists(log_file):
                print(f"Contents of {log_file}:")
                try:
                    with open(log_file, 'r') as f:
                        print(f.read())
                except Exception as e:
                    print(f"Could not read log file: {e}")
        else:
            print(f"Cluster correction (positive clusters) completed successfully")
        

        cluster_command = FSL_BIN_DIR + 'cluster -i ' + z_map_filename + \
                          ' -t -3.0 --oindex=' + cluster_index_filename_n + ' --olmax=' + \
                          cluster_peaks_filename_n + ' --othresh=' + corr_z_map_filename_n + \
                          ' -p 0.05 -d ' + str(dlh) + ' --volume=' + str(volume) + ' --mm > ' + out_dir + 'cluster_log_n.txt 2>&1'
        print(f"Running cluster correction (negative clusters) with DLH={dlh}, VOLUME={volume}")
        returncode = execute_bash_command(cluster_command, print_errors=True)
        if returncode != 0:
            print(f"ERROR: Cluster correction for negative clusters failed!")

            log_file = out_dir + 'cluster_log_n.txt'
            if os.path.exists(log_file):
                print(f"Contents of {log_file}:")
                try:
                    with open(log_file, 'r') as f:
                        print(f.read())
                except Exception as e:
                    print(f"Could not read log file: {e}")
        else:
            print(f"Cluster correction (negative clusters) completed successfully")


if __name__ == "__main__":
    event = sys.argv[1]


    contrast_vals = FirstLevel().get_contrast_vals(event)
    for contrast_val in contrast_vals:
        contrast_val_str = '-'.join([str(val) for val in contrast_val])
        cluster_correction = ClusterCorrection(event, contrast_val_str)
        cluster_correction.cluster_correct_zmap()