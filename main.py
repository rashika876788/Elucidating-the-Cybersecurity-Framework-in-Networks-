import os
import numpy as np
import pandas as pd
from numpy import matlib
import random as rn
from AOA import AOA
from GOA import GOA
from EOO import EOO
from Glob_Vars import Glob_Vars
from RBM import  RBM
from HHO import HHO
from Model_1D_CNN import Model_1D_CNN
from Model_Autoencoder import Model_AutoEncoder
from Model_DNN import Model_DNN
from Model_DTCN import Model_A_DTCN
from Model_LSTM import Model_LSTM
from Model_PROPOSED import Model_PROPOSED
from Model_RNN import Model_RNN
from Objective_Function import Objfun_Cls
from PROPOSED import PROPOSED
from Plot_Results import Confusion_matrix, Plot_ROC, Plot_Results, Plot_Fitness

no_of_dataset = 5
# Read Dataset1
an = 0
if an == 1:
    datas = []
    Directory = './Dataset/Dataset1/'
    File_List = os.listdir(Directory)
    for i in range(len(File_List)):
        if '$' in File_List[i]:
            pass
        else:
            filename = Directory + '/' + File_List[i]
            rawData = pd.read_excel(filename)
            rawData = rawData.drop('frame.time', axis=1)
            data = np.asarray(rawData['Label'])
            for i in range(len(data)):
                if data[i] == 'Benign':
                    data[i] = 0
                else:
                    data[i] = 1
            data1 = np.asarray(rawData['ip.src'])
            uni = np.unique(data1)
            for k in range(len(uni)):
                ind = np.where(data1 == uni[k])
                data1[ind[0]] = k + 1
            data2 = np.asarray(rawData['ip.dst'])
            uni = np.unique(data2)
            for k in range(len(uni)):
                ind = np.where(data2 == uni[k])
                data2[ind[0]] = k + 1
            # Pre-Processing
            pd.isnull('data1')  # locates missing data
            df = pd.DataFrame(rawData)
            # Replace with 0 values. Accepts regex.
            df.replace(np.NAN, 0, inplace=True)
            # Replace with zero values
            df.fillna(value=0, inplace=True)
            df.drop_duplicates()  # removes the duplicates
            dataset = np.array(df)
            np.save('Dataset1.npy', np.asarray(dataset))

# Read Dataset2
an = 0
if an == 1:
    datas = []
    Directory = './Dataset/Dataset2/'
    File_List = os.listdir(Directory)
    for i in range(len(File_List)):
        filename = Directory + '/' + File_List[i]
        rawData = pd.read_csv(filename)
        data = np.asarray(rawData['Protocol'])
        for i in range(len(data)):
            if data[i] == 'ICMP':
                data[i] = 1
            elif data[i] == 'TCP':
                data[i] = 2
            else:
                data[i] = 3
        data1 = np.asarray(rawData['src'])
        uni = np.unique(data1)
        for k in range(len(uni)):
            ind = np.where(data1 == uni[k])
            data1[ind[0]] = k + 1
        data2 = np.asarray(rawData['dst'])
        uni = np.unique(data2)

        for k in range(len(uni)):
            ind = np.where(data2 == uni[k])
            data2[ind[0]] = k + 1
        # Pre-Processing
        pd.isnull('data1')  # locates missing data
        df = pd.DataFrame(rawData)
        # Replace with 0 values. Accepts regex.
        df.replace(np.NAN, 0, inplace=True)
        # Replace with zero values
        df.fillna(value=0, inplace=True)
        df.drop_duplicates()  # removes the duplicates
        dataset = np.array(df)
        np.save('Dataset2.npy', np.asarray(dataset))

# Read Dataset3
an = 0
if an == 1:
    datas=[]
    Directory = './Dataset/Dataset3/'
    File_List = os.listdir(Directory)
    for i in range(len(File_List)):
        filename = Directory + '/' + File_List[i]
        rawData = pd.read_csv(filename)
        data = np.asarray(rawData[' Label'])
        for i in range(len(data)):
            if data[i] == 'BENIGN':
                data[i] = 0
            else:
                data[i] = 1
        # Pre-Processing
        pd.isnull('data1')  # locates missing data
        df = pd.DataFrame(rawData)
        # Replace with 0 values. Accepts regex.
        df.replace(np.NAN, 0, inplace=True)
        # Replace with zero values
        df.fillna(value=0, inplace=True)
        df.drop_duplicates()  # removes the duplicates
        dataset = np.array(df)
        np.save('Dataset3.npy', dataset)

# Read Dataset4
an = 0
if an == 1:
    str_type=[1, 2, 3, 41]
    rawDatas = []
    Directory = './Dataset/Dataset4/'
    File_List = os.listdir(Directory)
    All = []
    for i in range(len(File_List)):
        filename = Directory + '/' + File_List[i]
        with open(filename) as f:
            lines = f.readlines()
        Data = []
        for j in range(len(lines)):
            Data.append(np.asarray(lines[j].split(',')))
        Data = np.asarray(Data)
        New = np.zeros(Data.shape).astype('int')
        for j in range(Data.shape[1]):
            if j in str_type:
                if str_type[3] == j:
                    d = np.zeros((Data.shape[0])).astype('int')
                    ind = np.where(Data[:, j] == 'normal')
                    d[ind[0]] = 0
                    ind = np.where(Data[:, j] != 'normal')
                    d[ind[0]] = 1
                    New[:, j] = d
                else:
                    d = np.zeros((Data.shape[0])).astype('int')
                    uni = np.unique(Data[:, j])
                    for k in range(len(uni)):
                        ind = np.where(Data[:, j] == uni[k])
                        d[ind[0]] = k+1
                    New[:, j] = d.astype('int')
            else:
                New[:, j] = Data[:, j].astype('float')
        All.append(New)
    Dataset4 = np.concatenate((np.asarray(All[0]), np.asarray(All[1])), axis=0)
    datas=[]
    # Pre-Processing
    pd.isnull('data1')  # locates missing data
    df = pd.DataFrame(Dataset4)
    # Replace with 0 values. Accepts regex.
    df.replace(np.NAN, 0, inplace=True)
    # Replace with zero values
    df.fillna(value=0, inplace=True)
    df.drop_duplicates()  # removes the duplicates
    dataset = np.array(df)
    np.save('Dataset4.npy', dataset)

# Read Dataset 5
an = 0
if an == 1:
    str_type = ['protocol_type','service','flag','label']
    Directory = './Dataset/Dataset5/'
    File_List = os.listdir(Directory)
    All = []
    for i in range(len(File_List)):
        filename = Directory +'/' +File_List[i]
        rawData =pd.read_csv (filename)
        for j in range(len(str_type)):
            if str_type[j] == 'label':
                arr = np.zeros((len(np.asarray(rawData[str_type[j]])))).astype('int')
                ind = np.where(arr != 'normal')
                arr[ind[0]] = 1
            else:
                arr = np.asarray(rawData[str_type[j]])
                uni = np.unique(arr)
                for k in range(len(uni)):
                    ind = np.where(arr == uni[k])
                    arr[ind[0]] = k + 1
            rawData[str_type[j]] = arr
        # Pre-Processing
        pd.isnull('data1')  # locates missing data
        df = pd.DataFrame(rawData)
        # Replace with 0 values. Accepts regex.
        df.replace(np.NAN, 0, inplace=True)
        # Replace with zero values
        df.fillna(value=0, inplace=True)
        df.drop_duplicates()  # removes the duplicates
        dataset = np.array(df)
        np.save('Dataset5.npy',np.asarray(dataset))

# Read and Separate Target
an = 1
if an == 1:
    Targets = []
    Data = []
    for i in range(4,5):
        if i == 0:
            Dataset1 = np.load('Dataset1.npy',allow_pickle=True)
            Target = np.asarray(Dataset1[:,-1]).reshape(-1, 1).astype('int')
            data = np.delete(Dataset1,-1, 1)
        elif i == 1:
            Dataset2 = np.load('Dataset2.npy', allow_pickle=True)
            Target = np.asarray(Dataset2[:, 22]).reshape(-1, 1).astype('int')
            data = np.delete(Dataset2, 22, 1)
        elif i == 2:
            Dataset3 = np.load('Dataset3.npy', allow_pickle=True)
            Target = np.asarray(Dataset3[:, 78]).reshape(-1, 1).astype('int')
            data = np.delete(Dataset3, 78, 1)
        elif i == 3:
            Dataset4 = np.load('Dataset4.npy', allow_pickle=True)
            Target = np.asarray(Dataset4[:, 41]).reshape(-1, 1).astype('int')
            data = np.delete(Dataset4, 41, 1)
        else:
            Dataset5 = np.load('Dataset5.npy', allow_pickle=True)
            Target = np.asarray(Dataset5[:, 41]).reshape(-1, 1).astype('int')
            data = np.delete(Dataset5, 41, 1)
        Targets.append(Target)
        Data.append(data.astype('float'))
    np.save('Target.npy',Targets)
    np.save('Data.npy', Data)

# Optimal Weighted Feature fusion
an =0
if an == 1:
    Bestsol_Feat = []
    Fitness = []
    for i in range(5):
        Data = np.load('Data.npy',allow_pickle = True)[i][:10000,:]
        Targets = np.load('Target.npy', allow_pickle=True)[i][:10000,:]
        Glob_Vars.Data = Data
        Glob_Vars.Target = Targets
        Npop = 10
        Chlen = 10
        xmin = matlib.repmat([5,5,50,5,5,5,5,0.01,0.01,0.01], Npop, 1)
        xmax =matlib.repmat([255,50,250,255,50,255,50,0.99,0.99,0.99],Npop, 1)
        fname = Objfun_Cls
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = rn.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50
        print("HHO...")
        [bestfit1, fitness1, bestsol1, time1] = HHO(initsol, fname, xmin, xmax, Max_iter)

        print("EOO...")
        [bestfit2, fitness2, bestsol2, time2] = EOO(initsol, fname, xmin, xmax, Max_iter)

        print("AOA...")
        [bestfit4, fitness4, bestsol4, time3] = AOA(initsol, fname, xmin, xmax, Max_iter)

        print("GOA...")
        [bestfit3, fitness3, bestsol3, time4] = GOA(initsol, fname, xmin, xmax, Max_iter)

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)

        Bestsol_Feat.append([bestsol1,bestsol2,bestsol3,bestsol4,bestsol5])
        Fitness.append([fitness1.ravel(),fitness2.ravel(),fitness3.ravel(),fitness4.ravel(),fitness5.ravel()])
    np.save('BestSol.npy', Bestsol_Feat)
    np.save('Fitness.npy', Fitness)

# Optimized Weighted Feature Fusion
an = 1
if an == 1:
    autoencoder = []
    odcnn_FEAT = []
    rbm_FEAT =[]
    weighted_feat = []
    for i in range(5):
        # Data = np.load('Data.npy', allow_pickle=True)[i][:10000, :]
        # Target = np.load('Target.npy', allow_pickle=True)[i][:10000, :]
        sol = np.load('BestSol.npy', allow_pickle=True)[i][4, :]
        # Train_Data = Data
        # Train_Target = Target
        # Test_Data = Data
        # Test_Target = Target
        w1 = sol[7]
        w2 = sol[8]
        w3 = sol[9]
        # Feature from Autoencoder
        autoenc = Model_AutoEncoder(Train_Data, Train_Target, Test_Data, Test_Target, sol)
        odcnn = Model_1D_CNN(Data, Target,sol)
        rbm = RBM(Data.shape[0],hidden_size=int(sol[5]))
        # Train the RBM
        rbm.train(Data,epochs=int(sol[6]))
        # Extract the features
        features = rbm.weights
        rbms = np.resize(features, [features.shape[1], 100])
        Feature1 = w1 * autoenc
        Feature2 = w2 * odcnn
        Feature3 = w3 * rbms
        weighted_feature = Feature1 + Feature2 + Feature3
        autoencoder.append((np.reshape(autoenc, [autoenc.shape[1], autoenc.shape[0]])))
        odcnn_FEAT.append(odcnn)
        rbm_FEAT.append(rbms)
        weighted_feat.append(weighted_feature)
    np.save('Autoencoder_Feat.npy', autoencoder)
    np.save('1-DCNN_Feat.npy', odcnn_FEAT)
    np.save('RBM_Feat.npy', rbm_FEAT)
    np.save('Weighted_Feature.npy', weighted_feat)

# CLASSIFICATION
an = 0
if an == 1:
    Eval_all = []
    Epoch = [100,200,300,400,500]
    for k in range(5):
        Feat = np.load('Weighted_Feature.npy', allow_pickle=True)[k]
        Targets = np.load('Target.npy', allow_pickle=True)[k]
        EVAL = []
        for i in range(len(Epoch)):
            Eval = np.zeros((10, 14))
            Epochs = round(Targets.shape[0] * Epoch[i])
            Train_Data1 = Feat[:Epochs, :]
            Test_Data1 = Feat[Epochs:, :]
            Train_Target = Targets[:Epochs, :]
            Test_Target = Targets[Epochs:, :]
            Eval[5, :] = Model_RNN(Train_Data1, Train_Target, Test_Data1, Test_Target)
            Eval[6, :] = Model_LSTM(Train_Data1, Train_Target, Test_Data1, Test_Target)
            Eval[7, :] = Model_DNN(Train_Data1, Train_Target, Test_Data1, Test_Target)
            Eval[8, :] = Model_A_DTCN(Train_Data1, Train_Target, Test_Data1, Test_Target)
            Eval[9, :] = Model_PROPOSED(train_data, train_target, test_data, test_target)
            EVAL.append(Eval)
        Eval_all.append(EVAL)
    np.save('Eval_all.npy', np.asarray(Eval_all))

Plot_Results()
Confusion_matrix()
Plot_ROC()
Plot_Fitness()

