import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from mne.preprocessing import ICA
from mne.viz import plot_events
from pycrostates.preprocessing import extract_gfp_peaks, resample
from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from pycrostates.datasets import lemon
import seaborn as sns

# -----------------------------------------------------------------------------
# Basic Configuration
# -----------------------------------------------------------------------------
# Directory of the EEG data files
data_dir = r'C:\Users\18363\PycharmProjects\Microstate\try_anjinghappy'
# Path of the custom electrode montage file
montage_file_path = r'C:\Users\18363\PycharmProjects\Microstate\63_MNI.xlsx'
n_jobs = 4

# -----------------------------------------------------------------------------
# Load all valid EEG files (.vhdr with corresponding .vmrk)
# -----------------------------------------------------------------------------
vhdr_files = []
for f in os.listdir(data_dir):
    if f.endswith('.vhdr'):
        vhdr_path = os.path.join(data_dir, f)
        vmrk_path = os.path.splitext(vhdr_path)[0] + '.vmrk'
        if os.path.exists(vmrk_path):
            vhdr_files.append(vhdr_path)

print(vhdr_files)

# -----------------------------------------------------------------------------
# Initialize empty lists for results storage
# -----------------------------------------------------------------------------
individual_cluster_centers = list()
segmentation_params = list()
transition_matrices = list()
file_names = list()  # Store the file names of participants

# -----------------------------------------------------------------------------
# Batch process each participant's EEG data
# -----------------------------------------------------------------------------
for vhdr_file in vhdr_files:
    file_name = os.path.basename(vhdr_file)  # Get the file name
    print(file_name)
    file_names.append(file_name)

    # Load raw EEG data in BrainVision format
    raw = mne.io.read_raw_brainvision(vhdr_file, preload=True)

    # Load the custom electrode montage
    myStardart = pd.read_excel(montage_file_path, index_col=0)
    ch_names = np.array(myStardart.index)
    position = np.array(myStardart)
    sensorPosition = dict(zip(ch_names, position))
    mymontage = mne.channels.make_dig_montage(ch_pos=sensorPosition)

    # Set the electrode montage to raw data
    raw.set_montage(mymontage, on_missing='warn')

    # Resampling and band-pass filtering (2-20Hz)
    raw = raw.copy().resample(256)
    raw.filter(l_freq=2, h_freq=20)

    # Artifact removal using ICA
    ica = mne.preprocessing.ICA(n_components=20, random_state=42, max_iter=800)
    ica.fit(raw)
    cleaned = raw.copy()
    ica.apply(cleaned)

    # Re-reference to average reference
    cleaned.set_eeg_reference('average', projection=True)

    # Create Epochs
    # Critical Remarks:
    # 1. The EEG datasets were classified into folders based on combined conditions of reading environment and emotional state (e.g., anjinghappy represents quiet environment with happy mood, anjingsad represents quiet environment with sad mood).
    # 2. In each folder, the experimental trials were coded with distinct event IDs by text length: event ID 101 for long text trials, event ID 202 for short text trials.
    # 3. For analyzing other experimental conditions, it is only required to update the directory path (data_dir) and condition label, while the event ID mapping (101 for long text, 202 for short text) remains consistent across all conditions.
    events, event_id = mne.events_from_annotations(raw)
    print("Detected events:")
    print(events)
    print(f"Event IDs: {event_id}")
    event_id_select = {'long': 101}
    epochs = mne.Epochs(cleaned, events, event_id_select, tmin=-1.0, tmax=30.0, preload=True)

    # Extract GFP peaks for microstate analysis
    gfp_data = extract_gfp_peaks(epochs, min_peak_distance=3)

    # Individual-level microstate clustering (4 clusters)
    ModK_individual = ModKMeans(n_clusters=4, random_state=42)
    ModK_individual.fit(gfp_data, n_jobs=n_jobs)
    individual_cluster_centers.append(gfp_data.get_data())

    # Segment Epochs and compute microstate parameters
    segmentation = ModK_individual.predict(epochs)
    params = segmentation.compute_parameters()
    segmentation_params.append(params)

    # Calculate transition probability matrix
    transition_matrix = segmentation.compute_transition_matrix(stat='probability', ignore_repetitions=True)
    transition_matrices.append(transition_matrix)
    print(transition_matrix)

    # Plot heatmap of transition matrix
    ax = sns.heatmap(
        transition_matrix,
        annot=True,
        cmap="RdBu_r",
        vmin=-0.15,
        vmax=0.15,
        xticklabels=segmentation.cluster_names,
        yticklabels=segmentation.cluster_names,
    )
    ax.set_ylabel("From")
    ax.set_xlabel("To")
    plt.show()

# -----------------------------------------------------------------------------
# Group-level microstate clustering
# -----------------------------------------------------------------------------
group_cluster_centers = np.hstack(individual_cluster_centers)
print(group_cluster_centers.shape)
print(group_cluster_centers)
group_cluster_centers = ChData(group_cluster_centers, info=ModK_individual.info)

# Re-initialize ModKMeans for group-level clustering
ModK_group = ModKMeans(n_clusters=4, random_state=42)
ModK_group.fit(group_cluster_centers)
ModK_group.reorder_clusters(order=[1, 0, 3, 2])
ModK_group.rename_clusters(new_names=["A", "B", "C", "D"])
ModK_group.plot()

plt.show()

# -----------------------------------------------------------------------------
# Export microstate segmentation parameters to Excel
# -----------------------------------------------------------------------------
params_df = pd.DataFrame(segmentation_params)
params_df['File'] = file_names  # Add file name column
output_file = os.path.join(data_dir, 'Rest_Final_params.xlsx')
params_df.to_excel(output_file, index=False)
print(f"Segmentation parameters exported to {output_file}")

# -----------------------------------------------------------------------------
# Export transition matrix parameters to Excel (flattened)
# -----------------------------------------------------------------------------
n_clusters = 4
transition_matrices_flat = [mat.reshape(1, -1) for mat in transition_matrices]
transition_df = pd.DataFrame(np.vstack(transition_matrices_flat))
transition_df['File'] = file_names  # Add file name column
output_file_1 = os.path.join(data_dir, 'Rest_transition_matrix.xlsx')
transition_df.to_excel(output_file_1, index=False)
print(f"Transition matrix parameters exported to {output_file_1}")

# -----------------------------------------------------------------------------
# Visualization of Global Explained Variance (GEV)
# -----------------------------------------------------------------------------
data = [
    [params['0_gev'], params['1_gev'], params['2_gev'], params['3_gev']]
    for params in segmentation_params
]

plt.violinplot(np.array(data))
plt.title("Global Explained Variance (%)")
plt.xticks(
    ticks=range(1, len(ModK_group.cluster_names) + 1),
    labels=ModK_group.cluster_names,
)
plt.show()

# -----------------------------------------------------------------------------
# Calculate and print mean and standard deviation of GEV
# -----------------------------------------------------------------------------
data = np.array(data)
means = np.mean(data, axis=0)
stds = np.std(data, axis=0)
for i in range(len(means)):
    print(f"Microstate MS{i + 1} - Mean: {means[i]:.4f}, Std: {stds[i]:.4f}")

# -----------------------------------------------------------------------------
# Statistical analysis statement
# -----------------------------------------------------------------------------
'''
All statistical analyses were performed using SPSS 29.0 (IBM Corp., Armonk, NY, USA).
'''