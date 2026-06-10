import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis

def Cal_Madistance(points, Y):
    dist = np.empty((points.shape[0],1))
    
    mean_vec = np.mean(Y, axis=0)
    cov = np.cov(Y.T)
    inv_cov = np.linalg.pinv(cov)
    
    for i in range(points.shape[0]):
        dist[i] = mahalanobis(points[i], mean_vec, inv_cov)
    return dist

# load evaluation dataset
dataset = pd.read_excel('Evaluation dataset.xlsx')
X = dataset.iloc[:, 3:28].fillna(0.01)

# load training datasets of ML-based Cpx thermobarometers
dataset1 = pd.read_excel(r'.\Training dataset\P20-dataset.xlsx')
dataset2 = pd.read_excel(r'.\Training dataset\H21-dataset.xlsx')
dataset3 = pd.read_excel(r'.\Training dataset\J22-dataset.xlsx')
dataset4 = pd.read_excel(r'.\Training dataset\C23-dataset.xlsx')
dataset5_P = pd.read_excel(r'.\Training dataset\AL24_train_dataset_pressure.xlsx')
dataset5_T = pd.read_excel(r'.\Training dataset\AL24_train_dataset_temperature.xlsx')

# remove un-used feature columns for each thermobarometer
Y1 = dataset1.iloc[:, 1:26].fillna(0.01)
Y1_dropped = Y1.drop(['NiO_Cpx', 'P2O5_Cpx', 'NiO_Liq'], axis=1).values
X1_dropped = X.drop(['NiO_Cpx', 'P2O5_Cpx', 'NiO_Liq'], axis=1).values

Y2 = dataset2.iloc[:, 1:26].fillna(0.01)
Y2_dropped = Y2.drop(['H2O_Liq'], axis=1).values
X2_dropped = X.drop(['H2O_Liq'], axis=1).values

Y3 = dataset3.iloc[:, 1:26].fillna(0.01)
Y3_dropped = Y3.drop(['H2O_Liq'], axis=1).values
X3_dropped = X.drop(['H2O_Liq'], axis=1).values

Y4 = dataset4.iloc[:, 1:26].fillna(0.01).values
X4 = X.values

Y5_P = dataset5_P.iloc[:, 1:19].fillna(0.01).values
Y5_T = dataset5_T.iloc[:, 1:19].fillna(0.01).values
X5_dropped = X.drop(['K2O_Cpx', 'NiO_Cpx', 'P2O5_Cpx', 'Cr2O3_Liq', 'NiO_Liq', 'P2O5_Liq', 'H2O_Liq'], axis=1).values

# calculate mahalanobis distances (MD) of analyses in each training dataset
MD_P20_TR_Cpx_only = pd.DataFrame(Cal_Madistance(Y1_dropped[:, :10], Y1_dropped[:, :10]), columns=['MD'])
MD_P20_TR_Cpx_Liq = pd.DataFrame(Cal_Madistance(Y1_dropped, Y1_dropped), columns=['MD'])

MD_H21_TR_Cpx_only = pd.DataFrame(Cal_Madistance(Y2_dropped[:, :12], Y2_dropped[:, :12]), columns=['MD'])

MD_J22_TR_Cpx_only = pd.DataFrame(Cal_Madistance(Y3_dropped[:, :12], Y3_dropped[:, :12]), columns=['MD'])
MD_J22_TR_Cpx_Liq = pd.DataFrame(Cal_Madistance(Y3_dropped, Y3_dropped), columns=['MD'])

MD_C23_TR_Cpx_only = pd.DataFrame(Cal_Madistance(Y4[:, :12], Y4[:, :12]), columns=['MD'])

MD_AL24_TR_Cpx_only_P = pd.DataFrame(Cal_Madistance(Y5_P[:, :9], Y5_P[:, :9]), columns=['MD'])
MD_AL24_TR_Cpx_only_T = pd.DataFrame(Cal_Madistance(Y5_T[:, :9], Y5_T[:, :9]), columns=['MD'])

MD_AL24_TR_Cpx_Liq_P = pd.DataFrame(Cal_Madistance(Y5_P, Y5_P), columns=['MD'])
MD_AL24_TR_Cpx_Liq_T = pd.DataFrame(Cal_Madistance(Y5_T, Y5_T), columns=['MD'])

# determine mahalanobis distance (MD) threshold
print('P20 Cpx-only threshold (97.5%):', MD_P20_TR_Cpx_only['MD'].quantile(0.975))
print('P20 Cpx-Liq threshold (97.5%):', MD_P20_TR_Cpx_Liq['MD'].quantile(0.975))
print('H21 Cpx-only threshold (97.5%):', MD_H21_TR_Cpx_only['MD'].quantile(0.975))
print('J22 Cpx-only threshold (97.5%):', MD_J22_TR_Cpx_only['MD'].quantile(0.975))
print('J22 Cpx-Liq threshold (97.5%):', MD_J22_TR_Cpx_Liq['MD'].quantile(0.975))
print('C23 Cpx-only threshold (97.5%):', MD_C23_TR_Cpx_only['MD'].quantile(0.975))
print('Al24 Cpx-only threshold (P) (97.5%):', MD_AL24_TR_Cpx_only_P['MD'].quantile(0.975))
print('Al24 Cpx-only threshold (T) (97.5%):', MD_AL24_TR_Cpx_only_T['MD'].quantile(0.975))
print('AL24 Cpx-Liq threshold (P) (97.5%):', MD_AL24_TR_Cpx_Liq_P['MD'].quantile(0.975))
print('AL24 Cpx-Liq threshold (T) (97.5%):', MD_AL24_TR_Cpx_Liq_T['MD'].quantile(0.975))

# calculate mahalanobis distance (MD) between each analysis in evaluation dataset and training datasets

# MD_P20_Cpx_only
pd.DataFrame(Cal_Madistance(X1_dropped[:, :10], Y1_dropped[:, :10])).to_excel('To_P20_Cpx_only_MD.xlsx')
# MD_P20_Cpx_Liq
pd.DataFrame(Cal_Madistance(X1_dropped[dataset['Cpx-Liq'] == 'cpx±liq'], Y1_dropped)).to_excel('To_P20_Cpx_Liq_MD.xlsx')

# MD_H21_Cpx_only
pd.DataFrame(Cal_Madistance(X2_dropped[:, :12], Y2_dropped[:, :12])).to_excel('To_H21_Cpx_only_MD.xlsx')

# MD_J22_Cpx_only
pd.DataFrame(Cal_Madistance(X3_dropped[:, :12], Y3_dropped[:, :12])).to_excel('To_J22_Cpx_only_MD.xlsx')
# MD_J22_Cpx_Liq
pd.DataFrame(Cal_Madistance(X3_dropped[dataset['Cpx-Liq'] == 'cpx±liq'], Y3_dropped)).to_excel('To_J22_Cpx_Liq_MD.xlsx')

# MD_C23_Cpx_Liq
pd.DataFrame(Cal_Madistance(X4[:, :12], Y4[:, :12])).to_excel('To_C23_Cpx_only_MD.xlsx')

# MD_AL24_Cpx_only (P)
pd.DataFrame(Cal_Madistance(X5_dropped[:, :9], Y5_P[:, :9])).to_excel('To_AL24_P_Cpx_only_MD.xlsx')
# MD_AL24_Cpx_only (T)
pd.DataFrame(Cal_Madistance(X5_dropped[:, :9], Y5_T[:, :9])).to_excel('To_AL24_T_Cpx_only_MD.xlsx')
# MD_AL24_Cpx_Liq (P)
pd.DataFrame(Cal_Madistance(X5_dropped[dataset['Cpx-Liq'] == 'cpx±liq'], Y5_P)).to_excel('To_AL24_P_Cpx_Liq_MD.xlsx')
# MD_AL24_Cpx_Liq (T)
pd.DataFrame(Cal_Madistance(X5_dropped[dataset['Cpx-Liq'] == 'cpx±liq'], Y5_T)).to_excel('To_AL24_T_Cpx_Liq_MD.xlsx')