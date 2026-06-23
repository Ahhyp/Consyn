import pandas as pd
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
device = torch.device('cuda:0')

def get_Fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    nbits = 1024
    fpFunc_dict = {}
    fpFunc_dict['hashap'] = lambda m: rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(m, nBits=nbits)
    fp = fpFunc_dict['hashap'](mol)
    return np.asarray(fp)

def drug_cline_feature(entity_mapping: dict, dataset: str):
    if dataset == 'DrugCombDB':
        drug_smiles = './Data/DrugCombDB/drugsmiles.csv'
        cline_fea = './Data/DrugCombDB/Expression.csv'
    elif dataset == 'OncologyScreen':
        drug_smiles = './Data/OncologyScreen/drugsmiles.csv'
        cline_fea = './Data/OncologyScreen/Expression.csv'
    cline_feature = pd.read_csv(cline_fea, index_col=0)
    drug_features = pd.read_csv(drug_smiles, index_col=0)
    fingerprint = []
    expression = []
    for key in entity_mapping.keys():
        if key in cline_feature.index:
            temp = np.array(cline_feature.loc[key, :])
            expression.append(temp)
        elif key in drug_features.index:
            temp = np.array(drug_features.loc[key, :])
            feature = get_Fingerprint(temp[0])
            fingerprint.append(feature)
        else:
            continue
    expression = np.array(expression).astype(np.float32)
    fingerprint = np.array(fingerprint).astype(np.float32)
    return (torch.from_numpy(expression).to(device), torch.from_numpy(fingerprint).to(device))