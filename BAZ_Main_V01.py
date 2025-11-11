#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 16:18:03 2025

@author: zhangj
"""
# In[]
import os
import glob

import matplotlib.pyplot as plt
import matplotlib
plt.rc('font', family='Times New Roman')

from matplotlib.transforms import blended_transform_factory
from obspy import read,UTCDateTime, Stream
from obspy.geodetics import gps2dist_azimuth
import shutil
from obspy.io.sac.util import obspy_to_sac_header
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from keras.models import load_model


import math
from obspy.taup import TauPyModel
tp_model = TauPyModel(model='iasp91')

from obspy.geodetics import locations2degrees,gps2dist_azimuth, kilometers2degrees
import datetime
from multiprocessing.dummy import Pool
from scipy.spatial import Voronoi, voronoi_plot_2d

import numpy as np
from scipy.signal import detrend
import numpy as np

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from geopy.distance import distance as geodist
from geopy.distance import geodesic

import matplotlib.dates as mdates
# In[]
# ====================
def mean_without_outliers(x):
    m, s = x.mean(), x.std()
    return x[(x > m - 2*s) & (x < m + 2*s)].mean()

# ========== Quadrant correction Table I ==========
def apply_tableI_sign_fix(phi_deg, Z, N, E):
    czn = np.corrcoef(Z, N)[0,1]
    cze = np.corrcoef(Z, E)[0,1]
    cne = np.corrcoef(N, E)[0,1]
    s_zn, s_ze, s_ne = np.sign(czn), np.sign(cze), np.sign(cne)

    if (s_zn, s_ze, s_ne) == (+1, +1, +1):    # NE
        return phi_deg % 360
    elif (s_zn, s_ze, s_ne) == (-1, -1, +1):  # SW
    
        return (phi_deg + 180) % 360
    elif (s_zn, s_ze, s_ne) == (+1, -1, -1):  # NW
        return phi_deg % 360
    elif (s_zn, s_ze, s_ne) == (-1, +1, -1):  # SE
        return (phi_deg + 180) % 360
    else:
        return None   # Not sure

# ========== choose the direction ==========
def choose_orientation_incremental(phi_deg, w, S, C):
    ph = np.deg2rad(phi_deg)
    # 1: no flip
    S1 = S + w*np.sin(ph); C1 = C + w*np.cos(ph)
    R1 = np.hypot(S1, C1)
    # 2: flip 180°
    ph2 = ph + np.pi
    S2 = S + w*np.sin(ph2); C2 = C + w*np.cos(ph2)
    R2 = np.hypot(S2, C2)
    if R2 > R1:
        return (phi_deg + 180) % 360, S2, C2
    else:
        return phi_deg % 360, S1, C1


# ========== main funciton ==========
def compute_backazimuth(Z, N, E, fs,
                        tau_detect=6.25, kh=3.5, kl=1.5,
                        sweep=(0.0, 1.0), framelen=0.1, hop=0.05,
                        tau_frame=0.2, r_min=0.6, snr_min=5.0,t0=100,fiter=False,mode='frame'):
    """
    Single back-azimuth estimation.
    """
    # --- preprocess ---
    Z, N, E = detrend(Z), detrend(N), detrend(E)

    # --- short time window analysis ---
    rho_frame = np.exp(-1.0 / (tau_frame * fs)) # paramater for covariance
    i1 = int(t0 + sweep[0]*fs); i2 = int(t0 + sweep[1]*fs) # scan time window
    L  = int(framelen*fs); H = int(hop*fs) # L: window ; H: step;
    noise_var = np.var(Z[max(0,t0-int(3*fs)):t0]) + 1e-12 # var of noise data

    S=C=0.0; angles_fixed=[]; weights=[] # initial
    for s in range(i1, max(i1,i2-L+1), H):
        nseg, eseg, zseg = N[s:s+L], E[s:s+L], Z[s:s+L]
        if len(nseg)<L: break

        # Calculate intra-frame covariance + azimuth angle
        cnn=cee=cne=0.0
        if fiter:
            for n,e in zip(nseg,eseg):
                cnn = rho_frame*cnn + (1-rho_frame)*n*n
                cee = rho_frame*cee + (1-rho_frame)*e*e
                cne = rho_frame*cne + (1-rho_frame)*n*e
        else:
            cnn = np.mean(nseg*nseg)
            cee = np.mean(eseg*eseg)
            cne = np.mean(nseg*eseg)            
            
        C2 = np.array([[cnn,cne],[cne,cee]])
        w,v = np.linalg.eigh(C2); w1,w2 = w[-1],w[-2]
        uN,uE = v[:, -1]
        phi_raw = np.degrees(np.arctan2(uE,uN))%360
        r = 1 - w2/(w1+1e-12)
        snrz = np.var(zseg)/(noise_var)
        snre = np.var(eseg)/(noise_var)
        snrn = np.var(nseg)/(noise_var)
        snr = np.mean((snrz,snre,snrn))
        gap = w1-w2

        if (r>=r_min) and (snr>=snr_min):
            wgt = r*snr*gap
            if mode=='frame':
                # fixed
                phi_fixed = apply_tableI_sign_fix(phi_raw, zseg, nseg, eseg)
                if phi_fixed is None:
                    phi_fixed,S,C = choose_orientation_incremental(phi_raw,wgt,S,C)
                else:
                    ph=np.deg2rad(phi_fixed); S+=wgt*np.sin(ph); C+=wgt*np.cos(ph)
                angles_fixed.append(phi_fixed); weights.append(wgt)
            else:
                ph=np.deg2rad(phi_raw); S+=wgt*np.sin(ph); C+=wgt*np.cos(ph)
                angles_fixed.append(phi_raw); weights.append(wgt)

    # if len(angles_fixed)==0:
    if len(angles_fixed)<1:
        # raise RuntimeError("No reliable frames found.")
        return 0, 0, 0, 0, 0, 0
    
    if mode=="final":
        baz_raw = np.degrees(np.arctan2(S,C))%360
        baz = apply_tableI_sign_fix(baz_raw, Z[i1:i2], N[i1:i2], E[i1:i2])
        if baz is None: baz = baz_raw
    else:    
        baz = (np.degrees(np.arctan2(S,C))%360)
        
    R   = np.hypot(S,C)/(np.sum(weights)+1e-12)
    sigma = np.degrees(np.sqrt(max(1e-12,-2*np.log(max(R,1e-12)))))

    return baz, R, sigma, t0, np.array(angles_fixed), np.array(weights)

def read_slab2_contours(filename,trench_depth=-20):
    contours = []
    with open(filename, 'r') as f:
        contour = []
        depth = None
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                # contour
                if contour and depth == trench_depth:
                    contours.append(contour)
                contour = []
                #  depth
                parts = line.split()
                # depth 
                depth = float(parts[1])
            else:
                lon, lat, d = map(float, line.split()[:3])
                contour.append((lon, lat))
        # 
        if contour and depth == trench_depth:
            contours.append(contour)

    return contours
# read the slab file
contours = read_slab2_contours("./kur_slab2_dep_02.24.18_contours.in")

# In[] calculate the BAZ

sft=100 # 1s before P
sft1=400 # 4s after P
tp=1000 # tp arrival
fs=100 # freq

bands = [(1,12)] #bandpass
#=======you need download data from IRIS=========#
st=read('./event_waveform/*BH*')
#================================================#

dis_res=np.load('./dep_info_res_new.npz')['dis_res'] # download dis info extracted from USGS
baz_res=np.load('./baz_info_res_new.npz')['baz_res'] # download baz info extracted from USGS

for bps in bands:
    print(bps)
    st1=st.copy()
    # data=[tr.data for tr in st]
    data=[tr.filter("bandpass", freqmin=bps[0], freqmax=bps[1]).data for tr in st1]
    
    data=np.array(data)
    sttime=[tr.stats.starttime for tr in st]
    data=np.array(data).reshape((-1,3,6001))
    data=data.transpose((0,2,1))
    mean = data.mean(axis=(1,2), keepdims=True)
    std  = data.std(axis=(1,2), keepdims=True)
    data = (data - mean) / (std + 1e-12)
    
    # get ts
    max_indices = np.argmax(np.abs(data[...,:4000]), axis=1)
    max_index=np.max(max_indices,axis=1)
    # dist=(max_index-1000)*6.0/100
    
    swt=[]
    k=0
    for tr in st1[::3]:
        try:
            swt.append(tr.stats.sac.t2)
        except:
            swt.append(max_index[k]/100)
        k+=1
    dist=6.0*(np.array(swt)-10)
        
    # ts-tp
    index=np.where(max_index>2000)[0]
    
    dists=[]
    bazs=[]
    sigmas=[]
    event_datetimes=[]
    depths=[]
    err_dis=[]
    err_baz=[]
    ids=[]
    # for i in range(len(data)):
    for i in index:
        Z, N, E = data[i,tp-sft:tp+sft1,2], data[i,tp-sft:tp+sft1,1], data[i,tp-sft:tp+sft1,0]
        
        baz, R, sigma, t0, angles, weights = compute_backazimuth(Z,N,E,fs,sweep=(0.0, 1.0), framelen=0.1, hop=0.05,
                            tau_frame=0.2, r_min=0.6, snr_min=5.0,t0=100,mode='final')
        if R>0:
            bazs.append(baz)
            # baz
            idx1 = np.where(baz_res[:,0] == i)[0]
            if len(idx1)>0:
                err_baz.append( abs(baz-baz_res[idx1,1])%180 )
            sigmas.append(sigma)
            event_datetimes.append(sttime[i*3].datetime)
            ids.append(i)
            # distance
            idx1 = np.where(dis_res[:,0] == i)[0]
            if len(idx1)==0: 
                dists.append(np.min([dist[i],180]))
            else:
                dis=dis_res[idx1,1][0]
                
                err_dis.append(dis-np.min([dist[i],180]))
                dists.append(dis)

    bazs=np.array(bazs) 
    sigmas=np.array(sigmas)
    dists=np.array(dists)

    err_dis=np.array(err_dis)
    err_baz=np.array(err_baz)
    ids =  np.array(ids)
    
    print('Dis Mean: %d'%np.mean(err_dis))
    print('Dis STD: %d'%np.std(err_dis))
    print('Baz Mean: %d'%np.mean(err_baz))
    print('Baz STD: %d'%np.std(err_baz))
    
    t_float = mdates.date2num(event_datetimes)    

    bazs_new=[]
    for baz in bazs:
        if baz>180:
            baz=baz-180
        bazs_new.append(baz)

    plt.figure(dpi=600)
    plt.scatter(event_datetimes,bazs_new, c=t_float, cmap='viridis', s=3)
    plt.errorbar(event_datetimes,bazs_new, yerr=sigmas,
             fmt='o', ecolor='gray', capsize=3, label="Mean Baz ± 1σ")
    
    start = datetime.datetime(2025, 7, 20, 0, 0, 0)
    end   = datetime.datetime(2025, 7, 30, 0, 0, 0)
    plt.xlim(start, end)
    plt.xticks(rotation=45, ha='right')
    plt.gca().invert_yaxis()
    plt.title('Bandpass %s - %s (Hz)'%(bps[0],bps[1]))
    plt.show()
    
    # plt.figure(dpi=600)
    # plt.scatter(event_datetimes,bazs, c=t_float, cmap='viridis', s=3)
    # start = datetime.datetime(2025, 7, 20, 0, 0, 0)
    # end   = datetime.datetime(2025, 7, 30, 0, 0, 0)
    # plt.xlim(start, end)
    # plt.xticks(rotation=45, ha='right')
    # plt.gca().invert_yaxis()
    # plt.title('Bandpass %s - %s (Hz)'%(bps[0],bps[1]))
    # plt.show()    
    
    print('Reasonable: %d/%d'%(len(bazs[bazs<180]),len(bazs)))
    
df = pd.DataFrame({"time": event_datetimes, "baz": bazs_new,'dist':dists,'ids':ids})

# In[] plt all (Figure 2)
df.set_index("time", inplace=True)

# inx1=np.where(depths[:,0]==0)[0]
# inx2=np.where(depths[:,0]==1)[0]

# hourly_mean = df["baz"].resample("4H").mean()
# hourly_mean = df["baz"].resample("4H").apply(lambda x: trim_mean(x, proportiontocut=0.05))
hourly_mean = df["baz"].resample("4H").apply(mean_without_outliers)
hourly_std = df["baz"].resample("4H").std()
# hourly_median = df["baz"].resample("4H").median()


font2 = {'family' : 'Times New Roman',
     'weight' : 'bold',
     'size'   : 18,
     }
start = datetime.datetime(2025, 7, 20, 0, 0, 0)
end   = datetime.datetime(2025, 7, 30, 0, 0, 0)


# t_float = mdates.date2num(event_datetimes-datetime.datetime(2025, 7, 30, 0, 0, 0))  
ref_time = datetime.datetime(2025, 7, 30, 0, 0, 0)
# t_float = mdates.date2num(np.array(event_datetimes) - ref_time)
# t_float = [mdates.date2num(t - ref_time) for t in event_datetimes]
t_float = np.array([(t - ref_time).total_seconds() / (24*3600) for t in event_datetimes])

# --- plt ---
fig, axes = plt.subplots(2, 1, figsize=(10, 8), dpi=600, sharey=True)
cmap='viridis'

bazs_new=np.array(bazs_new)
event_datetimes=np.array(event_datetimes)

# 2. subplot 1（7/20–7/25）
start1 = datetime.datetime(2025, 7, 20, 0, 0, 0)
end1   = datetime.datetime(2025, 7, 25, 0, 0, 0)

# axes[0].scatter(event_datetimes[inx1], bazs_new[inx1], c=t_float[inx1], cmap=cmap, s=10, marker="o",label='Shallow')
# sc2=axes[0].scatter(event_datetimes[inx2], bazs_new[inx2], c=t_float[inx2], cmap=cmap, s=10, marker="s",vmin=-14, vmax=0,label='Deep')
sc2=axes[0].scatter(event_datetimes, bazs_new, c=t_float, cmap=cmap, s=10, marker="o",vmin=-14, vmax=0,label='Event')


axes[0].errorbar(hourly_mean.index, hourly_mean.values, yerr=hourly_std.values,
             fmt='x',color='black', ecolor='gray', capsize=3, label="Mean Baz ± 1σ")

# axes[0].scatter(hourly_median.index, hourly_median.values, c='black',marker='*', s=10)

axes[0].set_xlim(start1, end1)
axes[0].tick_params(labelsize=15)
# axes[0].invert_yaxis()
axes[0].set_ylabel("Back-azimuth (°)",font2)
# axes[0].set_title("2025-07-20 ~ 2025-07-25",font2)
axes[0].legend()

# 3. subplot 2（7/25–7/30）
start2 = datetime.datetime(2025, 7, 25, 0, 0, 0)
end2   = datetime.datetime(2025, 7, 30, 0, 0, 0)

axes[1].scatter(event_datetimes, bazs_new, c=t_float, cmap=cmap, s=10,marker="o")
# axes[1].scatter(event_datetimes[inx1], bazs_new[inx1], c=t_float[inx1], cmap=cmap, s=10, marker="o")
# axes[1].scatter(event_datetimes[inx2], bazs_new[inx2], c=t_float[inx2], cmap=cmap, s=10, marker="s")

axes[1].errorbar(hourly_mean.index, hourly_mean.values, yerr=hourly_std.values,
             fmt='x', color='black', ecolor='gray', capsize=3, label="Mean Baz ± 1σ")

axes[1].set_xlim(start2, end2)
axes[1].tick_params(labelsize=15)
# axes[1].invert_yaxis()
axes[1].set_ylabel("Back-azimuth (°)",font2)
# axes[1].set_title("2025-07-25 ~ 2025-07-30",font2)

# 
for ax in axes:
    ax.grid(True, alpha=0.3)
axes[1].set_xlabel("Time (Date)",font2)


plt.gca().invert_yaxis()

cbar_ax = fig.add_axes([0.99, 0.1, 0.01, 0.85])
cbar = fig.colorbar(sc2, cax=cbar_ax, orientation='vertical')#, fraction=0.04, pad=0.06)
cbar.set_label("Days", fontdict=font2)
cbar.ax.tick_params(labelsize=15)

plt.tight_layout()
plt.show()

# In[] plt figure2 (b)
# 4 hour
hrs=2 #12
hourly_mean = df["baz"].resample("%dH"%hrs).mean()
hourly_std = df["baz"].resample("%dH"%hrs).std()
hourly_mean_dist = df["dist"].resample("%dH"%hrs).mean()

# plt
plt.figure(figsize=(10, 5),dpi=600)
plt.errorbar(hourly_mean.index, hourly_mean.values, yerr=hourly_std.values,
             fmt='x', ecolor='gray', capsize=3, label="Mean Baz ± 1σ")

plt.xlabel("Time (Date)",font2)
plt.ylabel("Back-Azimuth (°)",font2)
# plt.title("Hourly Mean Back-Azimuth with Std")
plt.legend()
plt.grid(True)
plt.xlim(start, end)
plt.gca().invert_yaxis()
plt.tick_params(labelsize=15)
plt.xticks(rotation=45, ha='right')
plt.show()

# In[] 12 hrs migration (figure 3)
hrs= 4
hourly_mean = df["baz"].resample("%dH"%hrs).mean()
hourly_std = df["baz"].resample("%dH"%hrs).std()
hourly_mean_dist = df["dist"].resample("%dH"%hrs).mean()

sta_lat, sta_lon = 53.02, 158.65 

# event_times = event_datetimes
# bazs =  bazs_new # baz 
# baz_stds = 17*np.ones((len(bazs_new),))       #  ±5°
# distances = 110 *np.ones((len(bazs_new),))      # km

event_times = hourly_mean.index 
bazs = hourly_mean.values
baz_stds=hourly_std.values
distm=hourly_mean_dist.values

event_times=event_times[~np.isnan(baz_stds)]
bazs=bazs[~np.isnan(baz_stds)]
distances=distm[~np.isnan(baz_stds)]
baz_stds=baz_stds[~np.isnan(baz_stds)]

dist_bd=80
event_times=event_times[distances>dist_bd]
bazs=bazs[distances>dist_bd]
baz_stds=baz_stds[distances>dist_bd]
distances=distances[distances>dist_bd]


# distances = 1.2*110 *np.ones((len(bazs),)) 

fig = plt.figure(figsize=(8,8),dpi=600)
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([158.5, 161.1, 51.8, 54])  # 范围可调
ax.add_feature(cfeature.LAND)
ax.add_feature(cfeature.OCEAN)
ax.add_feature(cfeature.COASTLINE)

gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}


ax.plot(sta_lon, sta_lat, 'b^', markersize=10, label='Station')
# ax.plot(160.6816, 52.8301, 'r*', markersize=10, label='Mw 7.4')
# ax.plot(160.2637, 52.498, 'y*', markersize=10, label='Mw 8.8')

for i in range(len(event_times)):
    angles = np.linspace(bazs[i]-baz_stds[i], bazs[i]+baz_stds[i], 20)
    lats, lons = [], []
    for a in angles:
        end_point = geodist(kilometers=distances[i]).destination((sta_lat, sta_lon), a)
        lats.append(end_point.latitude)
        lons.append(end_point.longitude)
    ax.plot(lons, lats, 'gray', alpha=0.5)
    ax.fill(lons + [sta_lon], lats + [sta_lat], color='blue', alpha=0.1)

traj_lats, traj_lons = [], []
for i in range(len(event_times)):
    end_point = geodist(kilometers=distances[i]).destination((sta_lat, sta_lon), bazs[i])
    traj_lats.append(end_point.latitude)
    traj_lons.append(end_point.longitude)
cmap='viridis'
ref_time = datetime.datetime(2025, 7, 30, 0, 0, 0)
t_float2 = [(t - ref_time).total_seconds() / (24*3600) for t in event_times]
sc = ax.scatter(traj_lons, traj_lats, c=t_float2, cmap=cmap, s=20, zorder=3, vmin=-14, vmax=0)
# ax.plot(traj_lons, traj_lats, '-', color="gray", alpha=0.5)
# ax.plot(traj_lons, traj_lats, 'r-o', label='Foreshock migration')

vx_all, vy_all, v_all = [], [], []
for i in range(len(traj_lons)-2):
    ax.annotate('', xy=(traj_lons[i+1], traj_lats[i+1]), xytext=(traj_lons[i], traj_lats[i]),
                arrowprops=dict(arrowstyle="->", color='green', lw=1.0))

    # d = geodesic((traj_lats[i], traj_lons[i]), (traj_lats[i+1], traj_lons[i+1])).km
    d = np.sqrt((traj_lats[i]-traj_lats[i+1])**2+ (traj_lons[i]-traj_lons[i+1])**2)*111.11
    dt = (event_times[i+1] - event_times[i]).total_seconds()/3600  # 小时
    v = d/dt if dt>0 else np.nan
    v_all.append(v)
    az = np.degrees(np.arctan2(traj_lons[i+1]-traj_lons[i], traj_lats[i+1]-traj_lats[i])) % 360
    vx_all.append(v * np.sin(np.deg2rad(az)))
    vy_all.append(v * np.cos(np.deg2rad(az)))    
    mid_lon = (traj_lons[i]+traj_lons[i+1])/2
    mid_lat = (traj_lats[i]+traj_lats[i+1])/2
    # ax.text(mid_lon, mid_lat, f"{v:.1f} km/h", fontsize=7, ha="center", va="bottom")
vx_mean = np.mean(vx_all)
vy_mean = np.mean(vy_all)
v_mean = np.sqrt(vx_mean**2 + vy_mean**2)
az_mean = np.rad2deg(np.arctan2(vx_mean, vy_mean)) % 360

mid_lon = np.mean(traj_lons)
mid_lat = np.mean(traj_lats)
arrow_len = 0.3  
ax.arrow(mid_lon, mid_lat, arrow_len*np.sin(np.deg2rad(az_mean)), arrow_len*np.cos(np.deg2rad(az_mean)),
         color='red', width=0.005, head_width=0.03,zorder=5) #, label=f'Avg speed: {v_mean*24:.1f} km/day')
ax.text(mid_lon, mid_lat-0.3, f"{v_mean*24:.0f} km/day", fontsize=10, ha="center", 
        va="top", fontname='Times New Roman')

for contour in contours:
    lon, lat = zip(*contour)
    ax.plot(lon, lat, 'white', lw=0.8,linestyle='--') 
# main_ax.text(lon, lat, '-20 km')    
ax.text(159.7, 52.10, '-20 km', color='white', fontsize=10, fontweight='bold')
# 加 colorbar
cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.65)
cbar.set_label("Days")

ax.scatter(160.6816, 52.8301, c='r', marker='*', s=200, label='Mw 7.4',edgecolors='k',zorder=4)
ax.scatter(160.2637, 52.498,  c='yellow', marker='*', s=250, label='Mw 8.8',edgecolors='k',zorder=4)

ax.legend(loc='upper left')
plt.title('Foreshock migration based on single-station baz')
plt.show()

# In[]

print('Finished !!!')
# In[]


