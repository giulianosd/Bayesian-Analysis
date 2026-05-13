import sys
import os
import pickle
import numpy as np
import seaborn as sns
import pandas as pd
import math
import matplotlib.pyplot as plt
import pymc

from sklearn.decomposition import PCA
from numpy.linalg import inv
import sklearn, matplotlib
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor as gpr
from sklearn.gaussian_process import kernels as krnl
import scipy.stats as st
from scipy import optimize

import ptemcee
import h5py
from scipy.linalg import lapack
from multiprocessing import Pool
from multiprocessing import cpu_count
import time

import rpy2.robjects as robjects
from rpy2.robjects import numpy2ri

name="JETSCAPE_bayes"
#Saved emulator name
EMU='PbPb2760_emulators_scikit.dat'
# Where to save the figures and data files
PROJECT_ROOT_DIR = "Results"
FIGURE_ID = "Results/FigureFiles"
DATA_ID = "JETSCAPE_bayes/Data/"

if not os.path.exists(PROJECT_ROOT_DIR):
    os.mkdir(PROJECT_ROOT_DIR)

if not os.path.exists(FIGURE_ID):
    os.makedirs(FIGURE_ID)

if not os.path.exists(DATA_ID):
    os.makedirs(DATA_ID)

def image_path(fig_id):
    return os.path.join(FIGURE_ID, fig_id)

def data_path(dat_id):
    return os.path.join(DATA_ID, dat_id)

def save_fig(fig_id):
    plt.savefig(image_path(fig_id) + ".png", format='png')


model_param_dsgn = ['$N$[$2.76$TeV]',
 '$p$',
 '$\\sigma_k$',
 '$w$ [fm]',
 '$d_{\\mathrm{min}}$ [fm]',
 '$\\tau_R$ [fm/$c$]',
 '$\\alpha$',
 '$T_{\\eta,\\mathrm{kink}}$ [GeV]',
 '$a_{\\eta,\\mathrm{low}}$ [GeV${}^{-1}$]',
 '$a_{\\eta,\\mathrm{high}}$ [GeV${}^{-1}$]',
 '$(\\eta/s)_{\\mathrm{kink}}$',
 '$(\\zeta/s)_{\\max}$',
 '$T_{\\zeta,c}$ [GeV]',
 '$w_{\\zeta}$ [GeV]',
 '$\\lambda_{\\zeta}$',
 '$b_{\\pi}$',
 '$T_{\\mathrm{sw}}$ [GeV]']


##################  Emulator  ##################

design = pd.read_csv("pTonly_design.txt")

simulation = pd.read_csv("pTonly_simulation.txt")

X = design.values
Y = simulation.values

#print( "X.shape : "+ str(X.shape) )
#print( "Y.shape : "+ str(Y.shape) )

#Scaling the data to be zero mean and unit variance for each observables
SS  =  StandardScaler(copy=True)
#Singular Value Decomposition
u, s, vh = np.linalg.svd(SS.fit_transform(Y), full_matrices=True)
#print(f'shape of u {u.shape} shape of s {s.shape} shape of vh {vh.shape}')


'''
# print the explained raito of variance
fig, (ax1, ax2) = plt.subplots(1,2,figsize=(7,4))
#importance = pca_analysis.explained_variance_
importance = np.square(s[:10]/math.sqrt(u.shape[0]-1))
cumulateive_importance = np.cumsum(importance)/np.sum(importance)                          #plot PCs
idx = np.arange(1,1+len(importance))
ax1.bar(idx,importance)
ax1.set_xlabel("PC index")
ax1.set_ylabel("Variance")
ax2.bar(idx,cumulateive_importance)
ax2.set_xlabel(r"The first $n$ PC")
ax2.set_ylabel("Fraction of total variance")
plt.tight_layout()
plt.show()
'''

# If false, uses pre-trained emulators.
# If true, retrain emulators.
train_emulators = False
#Number of kept principal components
npc = 9

n_obs = 110

#whiten and project data to principal component axis (only keeping first npc PCs)
pc_tf_data=u[:,0:npc] * math.sqrt(u.shape[0]-1)
#print(f'Shape of PC transformed data {pc_tf_data.shape}')
#Scale Transformation from PC space to original data space
inverse_tf_matrix= np.diag(s[0:npc]) @ vh[0:npc,:] * SS.scale_.reshape(1,n_obs)/ math.sqrt(u.shape[0]-1)

prior_df = pd.read_csv("PbPb2760_prior.txt", index_col=0)
#print(prior_df.head())

design_max=prior_df.loc['max'].values
design_min=prior_df.loc['min'].values


import time
design=X
input_dim=len(design_max)
ptp = design_max - design_min
bound=zip(design_min,design_max)
if (os.path.exists(data_path(EMU))) and (train_emulators==False):
    print('Saved emulators exists and overide is prohibited')
    with open(data_path(EMU),"rb") as f:
        Emulators=pickle.load(f)
else:
    Emulators=[]
    for i in range(0,npc):
        start_time = time.time()
        kernel=1*krnl.RBF(length_scale=ptp,length_scale_bounds=np.outer(ptp, (4e-1, 1e2)))+ krnl.WhiteKernel(noise_level=.1, noise_level_bounds=(1e-2, 1e2))
        GPR=gpr(kernel=kernel,n_restarts_optimizer=4,alpha=0.0000000001)
        GPR.fit(design,pc_tf_data[:,i].reshape(-1,1))
        print(f'GPR score is {GPR.score(design,pc_tf_data[:,i])} \n')
        #print(f'GPR log_marginal likelihood {GPR.log_marginal_likelihood()} \n')
        print("--- %s seconds ---" % (time.time() - start_time))
        Emulators.append(GPR)

if (train_emulators==True) or not(os.path.exists(data_path(EMU))):
    with open(data_path(EMU),"wb") as f:
        pickle.dump(Emulators,f)



def predict_observables(model_parameters):
    """Predicts the observables for any model parameter value using the trained emulators.
    
    Parameters
    ----------
    Theta_input : Model parameter values. Should be an 1D array of 17 model parametrs.
    
    Return
    ----------
    Mean value and full error covaraiance matrix of the prediction is returened. """
    
    mean=[]
    variance=[]
    theta=np.array(model_parameters).flatten()
    
    if len(theta)!=17:
        raise TypeError('The input model_parameters array does not have the right dimensions')
    else: 
        theta=np.array(theta).reshape(1,17)
        for i in range(0,npc):
            mn,std=Emulators[i].predict(theta,return_std=True)
            mean.append(mn)
            variance.append(std**2)
    mean=np.array(mean).reshape(1,-1)
    inverse_transformed_mean=mean @ inverse_tf_matrix + np.array(SS.mean_).reshape(1,-1)
    variance_matrix=np.diag(np.array(variance).flatten())
    A_p=inverse_tf_matrix
    inverse_transformed_variance=np.einsum('ik,kl,lj-> ij', A_p.T, variance_matrix, A_p, optimize=False)
    return inverse_transformed_mean, inverse_transformed_variance





##################  MCMC  ##################

experiment = pd.read_csv("pTonly_experiment.txt")
exp = experiment.values

y_exp = exp[0,:]
y_exp_variance = exp[1,:]



def log_prior(model_parameters):
    """
    Uniform Prior. Evaluvate prior for model. 
    
    Parameters
    ----------
    model_parameters : 17 dimensional list of floats
    
    Return
    ----------
    unnormalized probability : float 
    
    If all parameters are inside bounds function will return 0 otherwise -inf"""
    X = np.array(model_parameters).reshape(1,-1)
    lower = np.all(X >= design_min)
    upper = np.all(X <= design_max)
    if (lower and upper):
        lp=0
    else:
        lp = -np.inf
    return lp


def mvn_loglike(y, cov):
    """
    Evaluate the multivariate-normal log-likelihood for difference vector `y`
    and covariance matrix `cov`:

        log_p = -1/2*[(y^T).(C^-1).y + log(det(C))] + const.

    The likelihood is NOT NORMALIZED, since this does not affect MCMC.  The
    normalization const = -n/2*log(2*pi), where n is the dimensionality.

    Arguments `y` and `cov` MUST be np.arrays with dtype == float64 and shapes
    (n) and (n, n), respectively.  These requirements are NOT CHECKED.

    The calculation follows algorithm 2.1 in Rasmussen and Williams (Gaussian
    Processes for Machine Learning).

    """
    # Compute the Cholesky decomposition of the covariance.
    # Use bare LAPACK function to avoid scipy.linalg wrapper overhead.
    L, info = lapack.dpotrf(cov, clean=False)

    if info < 0:
        raise ValueError(
            'lapack dpotrf error: '
            'the {}-th argument had an illegal value'.format(-info)
        )
    elif info < 0:
        raise np.linalg.LinAlgError(
            'lapack dpotrf error: '
            'the leading minor of order {} is not positive definite'
            .format(info)
        )

    # Solve for alpha = cov^-1.y using the Cholesky decomp.
    alpha, info = lapack.dpotrs(L, y)

    if info != 0:
        raise ValueError(
            'lapack dpotrs error: '
            'the {}-th argument had an illegal value'.format(-info)
        )
  #  print(L.diagonal())
    a=np.ones(len(L.diagonal()))*1e-10
    #print(a)
    #print(L)
   # L=L+np.diag(a)
    if np.all(L.diagonal()>0):
        return -.5*np.dot(y, alpha) - np.log(L.diagonal()).sum()
    else:
        print(L.diagonal())
        raise ValueError(
            'L has negative values on diagonal {}'.format(L.diagonal())
        )


# Covariance truncation error from keeping subset of PC is not included
def log_like(model_parameters):
    """
        Parameters
    ----------
    model_parameters : 17 dimensional list of floats
    
    Return
    ----------
    unnormalized probability : float 
        
    """
    mn,var=predict_observables(model_parameters)
    delta_y=mn-y_exp.reshape(1,-1)
    delta_y=delta_y.flatten()
    
    exp_var=np.diag(y_exp_variance)
    
    total_var=var + exp_var
    #only_diagonal=np.diag(total_var.diagonal())
    return mvn_loglike(delta_y,total_var)


# Covariance truncation error from keeping subset of PC is not included
def log_posterior(model_parameters):
    """
        Parameters
    ----------
    model_parameters : 17 dimensional list of floats
    
    Return
    ----------
    unnormalized probability : float 
    """
    
    mn,var=predict_observables(model_parameters)
    delta_y=mn-y_exp.reshape(1,-1)
    delta_y=delta_y.flatten()
    
    exp_var=np.diag(y_exp_variance)
    
    total_var=var + exp_var
    #only_diagonal=np.diag(total_var.diagonal())
    return log_prior(model_parameters) + mvn_loglike(delta_y,total_var)


# If false, uses pre-generated MCMC chains.
# If true, runs MCMC.
run_mcmc = False

# Here we actually perform the MCMC Sampling
filename = data_path(name+'ptemcee_closure')

ntemps=20
Tmax = np.inf

nwalkers = 170 # Typically 10*ndim
ndim = 17
nburnin = 500 # The number of steps it takes for the walkers to thermalize
niterations= 3750 # The number of samples to draw once thermalized
nthin = 10 # Record every nthin-th iteration

nthreads = 3 # Easy parallelization! 

min_theta = [1.625] # Lower bound for initializing walkers
max_theta = [24.79] # Upper bound for initializing walkers

if run_mcmc:

    # 2. Instantiate the sampler object with the parameters, data, likelihood, and prior.
    
    #sampler=PTSampler(ntemps, nwalkers, ndim, logl, logp, threads=nthreads, betas=betas)
    ptsampler_ex=ptemcee.Sampler(nwalkers, ndim, log_like, log_prior, ntemps, 
                      threads=nthreads, Tmax=Tmax)

    # 3. Initialize the walkers at random positions in our 99% prior range
    pos0 = design_min + (design_max - design_min) * np.random.rand(ntemps, nwalkers, ndim)

    # 4. Run the sampler's burn-in iterations
    print("Running burn-in phase")
    for p, lnprob, lnlike in ptsampler_ex.sample(pos0, iterations=nburnin,adapt=True):
        pass
    ptsampler_ex.reset() # Discard previous samples from the chain, but keep the position

    print("Running MCMC chains")
    # 5. Now we sample for nwalkers*niterations, recording every nthin-th sample
    for p, lnprob, lnlike in ptsampler_ex.sample(p, iterations=niterations, thin=nthin,adapt=True):
        pass 

    print('Done MCMC')

    mean_acc_frac = np.mean(ptsampler_ex.acceptance_fraction)
    print(f"Mean acceptance fraction: {mean_acc_frac:.3f}",
          f"(in total {nwalkers*niterations} steps)")
    
    # We only analyze the zero temperature MCMC samples
    
    #np.save(name+'ptemcee', )
   # closure_ex_chain = ptsampler_ex.chain[0, :, :, :].reshape((-1, ndim))
    samples = ptsampler_ex.chain[0, :, :, :].reshape((-1, ndim))
    samples_df= pd.DataFrame(samples, columns=model_param_dsgn)
    samples_df.to_csv(filename)
else:
    samples_df = pd.read_csv(filename, index_col=0)
    
et = time.time()
#print(f'Time it took to generate MCMC chain {et-st}')

#print(samples_df.shape)




##################  MAP  ##################

# If false, do not try to find the Maximum A posterior values.
find_map_param = False
if find_map_param == True:
    bounds=[(a,b) for (a,b) in zip(design_min,design_max)]
    rslt = optimize.differential_evolution(lambda x: -log_posterior(x), 
                                           bounds=bounds,
                                           maxiter=10000,
                                          disp=True,
                                          tol=1e-11,
                                         )
    print(rslt.x)


'''
MAP = [ ]


map_parameters = MAP
#truth = X_exp

sns.set_style("ticks")
n_samples_prior = 20000
prune = 10
sns.set_palette('bright')
observables_to_plot=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
g = sns.PairGrid(samples_df.iloc[0:n_samples_prior:prune,observables_to_plot], corner=True, diag_sharey=False)
g.map_lower(sns.kdeplot, color=sns.color_palette()[4], fill=True)
#g.map_upper(sns.kdeplot, shade=True, color=sns.color_palette()[0])
g.map_diag(sns.kdeplot, linewidth=2, shade=True, color=sns.color_palette()[4])
for n,i in enumerate(observables_to_plot):
    ax=g.axes[n][n]
    ax.axvline(x=map_parameters[i], ls='-', c=sns.color_palette()[9], alpha=0.95, label='MAP')

    ax.axvline(x=prior_df.values[0,i], ls='--', c=sns.color_palette()[8], label='prior')
    ax.axvline(x=prior_df.values[1,i], ls='--', c=sns.color_palette()[8], label='prior')

    #ax.text(0.0,1,s= f'{map_parameters[i]:.3f}',fontdict={'color':sns.color_palette()[9]}, transform=ax.transAxes)
    #ax.axvline(x=truth[i], ls='--', c=sns.color_palette()[3], label = 'Truth')
    #ax.text(0.6,1,s= f'{truth[i]:.3f}',fontdict={'color':sns.color_palette()[3]}, transform=ax.transAxes)
    if n==0:
        legend_handles, labels = ax.get_legend_handles_labels()

for ax in g.axes.flatten():
    if ax is not None:
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_fontsize(6)
        for label in ax.get_yticklabels():
            label.set_rotation(0)
            label.set_fontsize(6)

for ax, label in zip(g.axes[:, 0], g.y_vars):
    if ax is not None:
        ax.set_ylabel(label, rotation=45, labelpad=20, fontsize=9)
for ax, label in zip(g.axes[-1, :], g.x_vars):
    if ax is not None:
        ax.set_xlabel(label, rotation=20, labelpad=1, fontsize=9)

            
plt.tight_layout()
plt.subplots_adjust(left=0.055, bottom=0.08, top=0.98, right=0.98)
if legend_handles:
    g.figure.legend(legend_handles, labels, loc='upper right', bbox_to_anchor=(0.98, 0.98), frameon=True)
save_fig(name)
plt.show()
'''




################## MCMC tests and HPD interval ##################

#in R, hpd interval and Raftery and Lewis
'''
numpy2ri.activate()

robjects.r('library(coda)')

r_matrix = robjects.r.matrix(samples_df.values, nrow=samples_df.shape[0], ncol=samples_df.shape[1])

robjects.r.assign("mcmc_chain", r_matrix)
robjects.r('mcmc_chain <- mcmc(mcmc_chain)')


raftery_result = robjects.r('raftery.diag(mcmc_chain)')
print("Raftery and Lewis Diagnostic:")
print(raftery_result)
'''
'''
hpd_result = robjects.r('HPDinterval(mcmc_chain, prob=0.90)')
#print("\nHPD Interval:")
#print(hpd_result)

MAP = np.array(MAP)
MAP_error = hpd_result - MAP[:, None]

#print(MAP_error)

map_with_error = pd.DataFrame({
    'Param': model_param_dsgn,
    'MAP': MAP,
    'Error Low': MAP_error[:, 0],
    'Error High': MAP_error[:, 1]
})

print(map_with_error)

#map_with_error.to_csv("MAP_90hpd.csv", index=False)
'''

'''
#Trace plots
x_values = range(0, samples_df.shape[0])
for i in range(0, samples_df.shape[1]):
    plt.figure(figsize=(8, 5))
    plt.plot(x_values, samples_df.values[:,i], label=i, linewidth=0.3)
    plt.title("Trace plot")
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
'''




################## Prediction on MAP ##################
'''
MAP = [ ]

predicted, error = predict_observables(MAP)

print(predicted)
'''

'''
ratio = np.zeros(len(y_exp))

for i in range(0, len(y_exp)):
    ratio[i] = predicted[0,i]/y_exp[i]

plt.figure(figsize=(8, 5))
plt.scatter(range(len(ratio)), ratio, color='b', s=20, label='Data Points')
plt.title("Predicted/Expected")
plt.xlabel("Index")
plt.ylabel("Value")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
'''

'''
x_values = range(len(y_exp))
plt.figure(figsize=(8, 5))
#plt.scatter(x_values, predicted[0,:], color='r', s=20, label='predicted')
plt.errorbar(x_values, predicted[0,:], yerr=np.sqrt(np.diag(error)), fmt='o', color='r', ecolor='r', elinewidth=1, capsize=3, label='predicted')
plt.errorbar(x_values, y_exp, yerr=np.sqrt(y_exp_variance), fmt='o', color='b', ecolor='b', elinewidth=1, capsize=3, label='expected')
plt.title("Predicted/Expected - MAP")
plt.xlabel("Index")
plt.ylabel("Value")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
'''



