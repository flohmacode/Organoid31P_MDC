import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

data = pd.read_csv("./simple_fit_helene.csv")
name = ['leupold_dec','leupold_feb','jojo_april','aga_november','fabio_november']

frames = []
for key,value in enumerate(name):
    #GET SCANTIME
    st = np.load(f'./processed_data/{value}/scantime.npy', allow_pickle=True)
    t_min = np.array([(t - st[0]).total_seconds() / 60 for t in st])
    #data = data.reset_index()                               # 'name' -> normal column

    sub = data[data['dataset']==value].copy()
    print(sub)
    sub = sub[sub['scan_no']<len(t_min)]
    sub['scantime'] = t_min[sub['scan_no'].astype(int).values]
    frames.append(sub)

    if value == 'leupold_dec':
        sub = sub[sub['scantime']<250] # bc for comparasion
    #if value == "aga_november":
    #    sub = sub[sub['scan_no'] <= sub['scan_no'].max() ] # bc the last two have no organoids

    fig,ax = plt.subplots()
    plt.title(f'Experiment No. {key+1}')
    sns.lineplot(data=sub, x='scantime', y='amplitude', hue='peak',marker="o")
    plt.xlabel('time [min]')
    plt.ylabel('Amplitude')
    plt.grid()
    sns.move_legend(ax,"upper left",bbox_to_anchor=(1, 1),title ="31P Metabolites" )
    plt.savefig(f'./fig/{value}.svg',bbox_inches='tight')
    

data = pd.concat(frames, ignore_index=True)

sub = data[(data['peak']== 'BATP')&(data['scantime']<200)]
plt.figure()
plt.title('Trends of BATP in multiple Experiments')
sns.lineplot(data=sub,x='scantime',y='amplitude',hue='dataset')
#plt.show()

sub2 = data[(data['peak']== 'PI')&(data['scantime']<200)]
plt.figure()
plt.title('Trends of Pi in multiple Experiments')
sns.lineplot(data=sub2,x='scantime',y='amplitude',hue='dataset')
#plt.show()

# ---------- AVERAGE OF SELECTED EXPERIMENTS ----------
avg_sets = ['leupold_feb', 'jojo_april', 'aga_november']
avg = data[data['dataset'].isin(avg_sets)].copy()

# keep only peaks measured in ALL experiments (drops PI2, which only exists in aga)
common_peaks = set.intersection(
    *[set(avg.loc[avg['dataset'] == d, 'peak'].unique()) for d in avg_sets]
)
avg = avg[avg['peak'].isin(common_peaks)]

# common time grid: overlap of all experiments, step = typical scan spacing
t_start = max(avg.loc[avg['dataset'] == d, 'scantime'].min() for d in avg_sets)
t_end   = min(avg.loc[avg['dataset'] == d, 'scantime'].max() for d in avg_sets)  # shortest run (aga)
step    = np.median([np.median(np.diff(np.sort(avg.loc[avg['dataset'] == d, 'scantime'].unique())))
                     for d in avg_sets])
grid = np.arange(t_start, t_end + 1e-9, step)

# interpolate every (dataset, peak) onto the grid
rows = []
for (d, p), g in avg.groupby(['dataset', 'peak']):
    g = g.groupby('scantime', as_index=False)['amplitude'].mean().sort_values('scantime')
    rows.append(pd.DataFrame({
        'dataset': d,
        'peak': p,
        'scantime': grid,
        'amplitude': np.interp(grid, g['scantime'], g['amplitude']),
    }))
avg_interp = pd.concat(rows, ignore_index=True)

# plot: line = mean over experiments, band = SD
fig, ax = plt.subplots()
plt.title('Longitudinal Trends of 31P Resonances (n=3)')
sns.lineplot(data=avg_interp, x='scantime', y='amplitude', hue='peak',
             estimator='mean', errorbar='sd', marker='o', ax=ax)
plt.xlabel('time [min]')
plt.ylabel('Amplitude')
plt.grid()
sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1), title="31P Metabolites")
plt.savefig('./fig/average_3exp.svg', bbox_inches='tight')