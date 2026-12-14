'''
Droplet Growth Lab | Final Project CLIMATE410
Jackson Fenner, Fall 2026, CLIMATE410
Used to generate figures and such for droplet growth lab

This script should be used as reference for the 'droplet growth lab'
The figures created are used in the 'droplet growth lab key'

Code is separated by-question with clear distinctions between the two.

'''
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.integrate import solve_ivp
from cycler import cycler
from collections.abc import Iterable
import pandas as pd
from pathlib import Path

DEBUG = False

plt.rcParams['figure.dpi'] = 150
plt.rcParams['figure.titlesize'] = 24
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.facecolor'] = 'whitesmoke'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.titlepad'] = 20
plt.rcParams['lines.linewidth'] = 1.6
plt.rcParams['legend.facecolor'] = 'oldlace'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['axes.grid'] = True
colors = ['teal','darkmagenta', 'darkgoldenrod', 'firebrick' ]
linestyles = ['-', ':', '--', '-.']
custom_cycler = (cycler(color=colors) + cycler(linestyle=linestyles))
plt.rcParams['axes.prop_cycle'] = custom_cycler
# create a small function to change from seconds to minutes
s2m = lambda x, _: f'{x/60:g}'
s2hr = lambda x, _: f'{x/3600:0.2f}'

##################################################################################################
# ██████╗ ██╗   ██╗███████╗███████╗████████╗██╗ ██████╗ ███╗   ██╗     ██████╗ ███╗   ██╗███████╗#
#██╔═══██╗██║   ██║██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ██╔═══██╗████╗  ██║██╔════╝#
#██║   ██║██║   ██║█████╗  ███████╗   ██║   ██║██║   ██║██╔██╗ ██║    ██║   ██║██╔██╗ ██║█████╗  #
#██║▄▄ ██║██║   ██║██╔══╝  ╚════██║   ██║   ██║██║   ██║██║╚██╗██║    ██║   ██║██║╚██╗██║██╔══╝  #
#╚██████╔╝╚██████╔╝███████╗███████║   ██║   ██║╚██████╔╝██║ ╚████║    ╚██████╔╝██║ ╚████║███████╗#
# ╚══▀▀═╝  ╚═════╝ ╚══════╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝     ╚═════╝ ╚═╝  ╚═══╝╚══════╝#
##################################################################################################

### Create the initial rate of change function
def dr_dt(t, r, G = 50.0, S = 1.00):
    '''
    Calculates the rate of change of droplet radius
    ===============
        Inputs
    ===============
    r: float
        Radius of droplet [micron]
    G: float
        Growth constant [microns^2 / s]
    S: float
        Saturation [unitless]
    ===============
        Returns
    ===============
    rate: float
        Growth rate of the droplet at current time [micron / s]
    '''
    rate = (1 / r) * G * (S - 1)
    return rate
## Function to get a single euler forward step
def euler_step(r, dr_dt, dt):
    '''
    Calculate the next Euler forward timestep (first order)
    ===============
        Inputs
    ===============
    r:  float
        Radius of droplet [micron] at current timestep
    dr_dt:  float
        Growth rate of the droplet [micron / s]
    dt: float
        Size of time step [s]
    ===============
        Returns
    ===============
    next_r: float
        Radius at the next timestep
    '''
    next_r = (r + dt*dr_dt)
    return next_r

# define our start and stopping radii
r_0 = 10.0    #microns
r_f = 250.0   #microns
# have our start radius be our 'current'
curr_r = r_0
# Define our G and S constant values
G = 100     #micron^2 / s
S = 1.01    #saturation
# Place the initial radius in the radii vector
radii = [r_0]
dt = 1 #second
# While the droplet radius is below the goal radius
t = 0

while(curr_r <= r_f):
    if DEBUG:
        print(f"Current radius:\t{curr_r:0.5f} micron")
    # calculate our current rate of change
    curr_rate = dr_dt(t, curr_r, G = G, S = S)
    # forward euler step using the rate above and our current radius
    next_r = euler_step(r = curr_r, dr_dt = curr_rate, dt = dt)
    # add this new radius to the radii list
    radii.append(next_r)
    # use the new radius as our current radius (for next time step)
    curr_r = next_r
time = np.arange(0, len(radii), dt)
ms = 12
padding = 20
fig, ax = plt.subplots(1, 1)
ax.xaxis.set_major_formatter(s2hr)
ax.plot(time, radii)
ax.set_xlabel("Time Elapsed (Hours)")
ax.set_ylabel("Droplet Size ($\\mu m$)")
ax.set_title("Droplet Size over Time")
ax.plot(time[0], radii[0], label = 'Droplet Start',
        marker = '*', linestyle = 'none', ms = ms
)
ax.plot(time[-1], radii[-1], label = 'Stop Time',
        marker = '*', linestyle = 'none', ms = ms
)
ax.vlines(time[-1], ymin = -padding, ymax = radii[-1] + padding,
        linestyle = 'dashed', color = 'black', linewidth = 1,
        label = f"Growth Time: {time[-1]/3600:.2f}hrs",
        zorder = 1)
ax.legend()
ax.set_ylim(radii[0] - padding, radii[-1] + padding)
plt.tight_layout()
plt.show()

###################################################################################################
# ██████╗ ██╗   ██╗███████╗███████╗████████╗██╗ ██████╗ ███╗   ██╗    ████████╗██╗    ██╗ ██████╗ #
#██╔═══██╗██║   ██║██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ╚══██╔══╝██║    ██║██╔═══██╗#
#██║   ██║██║   ██║█████╗  ███████╗   ██║   ██║██║   ██║██╔██╗ ██║       ██║   ██║ █╗ ██║██║   ██║#
#██║▄▄ ██║██║   ██║██╔══╝  ╚════██║   ██║   ██║██║   ██║██║╚██╗██║       ██║   ██║███╗██║██║   ██║#
#╚██████╔╝╚██████╔╝███████╗███████║   ██║   ██║╚██████╔╝██║ ╚████║       ██║   ╚███╔███╔╝╚██████╔╝#
# ╚══▀▀═╝  ╚═════╝ ╚══════╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝       ╚═╝    ╚══╝╚══╝  ╚═════╝ #
###################################################################################################

total_time = 31200 #seconds

dt_range = np.geomspace(0.01, 120, 60, endpoint=True) #0.1 to 100 seconds, with 10 evenly spaced values
final_radii = []
r_0 = 10 #microns
# Loop through each dt
for curr_dt in dt_range:
    # create spaces overwhich to calculate the droplet growth
    timeline = np.linspace(0, total_time, int(total_time // curr_dt), endpoint=True)
    curr_r = r_0
    # calculate the droplet for each time in the timeseries
    for time in timeline:
        curr_rate = dr_dt(t=0, r= curr_r, G = G, S = S)
        next_r = euler_step(curr_r, dr_dt = curr_rate, dt = curr_dt)
        curr_r = next_r
    if DEBUG:
        print(f'dT\t=\t{curr_dt} s')
        print(f'R_f\t=\t{curr_r:0.3f} micron')
    final_radii.append(curr_r)

fig, ax = plt.subplots(1, 1, figsize = (8, 4))
ax.semilogx(dt_range, final_radii, zorder = 3, label = 'Estimated Radius')
ax.set_xlabel("Timestep Size $\\Delta t [s]$")
ax.set_ylabel("Final Radius ($\\mu m$)")
ax.set_title("Final Radius Estimate vs. Timestep Size")
# label the final growth time
ax.hlines(y = 250, xmin = -padding, xmax = 2e2,
          label = 'Actual Final Radius = 250 $\\mu m$', linestyles = '--',
          color = 'black', zorder = 2)
ax.legend()
plt.tight_layout()
plt.show()


################################################################################################################
# ██████╗ ██╗   ██╗███████╗███████╗████████╗██╗ ██████╗ ███╗   ██╗    ████████╗██╗  ██╗██████╗ ███████╗███████╗#
#██╔═══██╗██║   ██║██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ╚══██╔══╝██║  ██║██╔══██╗██╔════╝██╔════╝#
#██║   ██║██║   ██║█████╗  ███████╗   ██║   ██║██║   ██║██╔██╗ ██║       ██║   ███████║██████╔╝█████╗  █████╗  #
#██║▄▄ ██║██║   ██║██╔══╝  ╚════██║   ██║   ██║██║   ██║██║╚██╗██║       ██║   ██╔══██║██╔══██╗██╔══╝  ██╔══╝  #
#╚██████╔╝╚██████╔╝███████╗███████║   ██║   ██║╚██████╔╝██║ ╚████║       ██║   ██║  ██║██║  ██║███████╗███████╗#
# ╚══▀▀═╝  ╚═════╝ ╚══════╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝       ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚══════╝#
################################################################################################################

# create the rk45 solutions
rk45_solve = solve_ivp(dr_dt, # function is dr_dt
                t_span = [0, total_time],   #from t = 0, t = 32100s
                y0 = [10],                  #initial condition is r = 10micron
                method = 'RK45',            #explicity using RK45 solver
                args = (G, S),              #Pass the G and S arguments to dr_dt
)

# thirdorder timestepping function
def third_order_step(r, dt, G, S):
    '''
    Calculates the next droplet radius to the third-order estimate
    ===============
        Inputs
    ===============
    r:  float
        Radius of droplet [micron] at current timestep
    dt: float
        Size of time step [s]
    G:  float
        Growth constant, [micron^2 / s]
    S:  float
        Saturation [unitless]
    ===============
        Returns
    ===============
    next_r: float
        Radius at the next timestep
    '''
    k = G * (S - 1)
    next_step = ( r
                 + dt* (k / r)
                 - (dt**2 * (k**2 / (2 * r**3) ) )
                 + (dt**2 * (k**3 / (2 * r**5) ) )
                )
    return next_step


radii_thirdorder = [r_0]
dt = 1 #second
# While the droplet radius is below the goal radius
t = 0
curr_r = 10
while(curr_r <= r_f):
    if DEBUG:
        print(f"Current radius:\t{curr_r:0.5f} micron")
    # calculate our next step using thirdorder
    next_r = third_order_step(curr_r, dt, G, S)
    # add this new radius to the radii list
    radii_thirdorder.append(next_r)
    # use the new radius as our current radius (for next time step)
    curr_r = next_r

time_thirdorder = np.arange(0, len(radii_thirdorder), dt)
# plot the different solver solutions
plt.plot(time_thirdorder, radii_thirdorder, label = 'Third Order')
plt.plot(rk45_solve.t, rk45_solve.y[0,:], label = 'RK45')
plt.plot(np.arange(0, len(radii), dt), radii, label = 'Euler')
plt.title("Droplet Growth Estimates using Various Solvers")
plt.xlabel("Time Elapsed ($s$)")
plt.ylabel("Droplet Radius ($\\mu m$)")
plt.legend()
plt.show()

print(f"\tFinal Droplet Radius")
print(f"Third-Order:\t{radii_thirdorder[-1]:.5f}")
print(f"First-Order:\t{radii[-1]:.5f}")
print(f"RK45:\t\t{rk45_solve.y[0,-1]:.5f}")

#########################################################################################################
# ██████╗ ██╗   ██╗███████╗███████╗████████╗██╗ ██████╗ ███╗   ██╗    ███████╗ ██████╗ ██╗   ██╗██████╗ #
#██╔═══██╗██║   ██║██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ██╔════╝██╔═══██╗██║   ██║██╔══██╗#
#██║   ██║██║   ██║█████╗  ███████╗   ██║   ██║██║   ██║██╔██╗ ██║    █████╗  ██║   ██║██║   ██║██████╔╝#
#██║▄▄ ██║██║   ██║██╔══╝  ╚════██║   ██║   ██║██║   ██║██║╚██╗██║    ██╔══╝  ██║   ██║██║   ██║██╔══██╗#
#╚██████╔╝╚██████╔╝███████╗███████║   ██║   ██║╚██████╔╝██║ ╚████║    ██║     ╚██████╔╝╚██████╔╝██║  ██║#
# ╚══▀▀═╝  ╚═════╝ ╚══════╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝    ╚═╝      ╚═════╝  ╚═════╝ ╚═╝  ╚═╝#
#########################################################################################################

# Set the parameters for this experiment
S = 1.02 #supersaturation
G = 150  #microns^2 / ss
r_0 = 10   #microns
r_f = 1000 #microns
radii_rain = [r_0]
curr_r = r_0
dt = 1 #second
# Model the droplet growth
while(curr_r <= r_f):
    next_r = third_order_step(curr_r, dt = dt, G = G, S = S)
    radii_rain.append(next_r)
    curr_r = next_r
# calculate the total growth time
total_time_rain = len(radii_rain)*dt
# create the raingrowth timeseries
time_rain = np.arange(0, len(radii_rain), dt)
# plot the rain timeseries
fig, ax = plt.subplots(1, 1)
ax.plot(time_rain, radii_rain, label = 'R_0 = 10$\\mu m$')
# change the xaxis to be in hours
ax.xaxis.set_major_formatter(s2hr)
ax.set_xlabel("Time Elapsed (Hours)")
ax.set_ylabel("Droplet Size ($\\mu m$)")
ax.set_title("Raindroplet Growth")
# label the growth time on the plot
ax.text(
    x = (time_rain[-1] - 5e4),
    y = (radii_rain[-1] - 3.5e2),
    s = ("Total Time: \n $\\Delta t$" + f" = {total_time_rain/3600:0.3f}hrs"),
    bbox = dict(boxstyle = 'round', facecolor = 'oldlace')
)
# set the ticks are every 5 hours up to 50 hours
ax.set_xticks(
    np.arange(0, 180000+18000, 18000),
)
plt.show()