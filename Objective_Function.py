import numpy as np
from Glob_Vars import Glob_Vars
from Model_1D_CNN import Model_1D_CNN
from Model_Autoencoder import Model_AutoEncoder
from Model_PROPOSED import Model_PROPOSED
from RBM import RBM

def Objfun_Cls(Soln):
    if Soln.ndim == 2:
        v = Soln.shape[0]
        Fitn = np.zeros((Soln.shape[0], 1))
    else:
        v = 1
        Fitn = np.zeros((1, 1))
    for i in range(v):
        soln = np.array(Soln)

        if soln.ndim == 2:
            sol = Soln[i]
        else:
            sol = Soln
        Data = Glob_Vars.Data
        Target = Glob_Vars.Target
        w1 = sol[7]
        w2 = sol[8]
        w3 = sol[9]
        Train_Data = Data
        Train_Target = Target
        Test_Data = Data
        Test_Target = Target
        # Feature from Autoencoder
        autoenc = Model_AutoEncoder(Train_Data, Train_Target, Test_Data, Test_Target,sol)
        autoenc = np.reshape(autoenc, [autoenc.shape[1], autoenc.shape[0]])
        odcnn = Model_1D_CNN(Data, Target,sol)
        rbm = RBM(Data.shape[0], hidden_size=int(sol[5]))
        # Train the RBM
        rbm.train(Data,epochs=int(sol[6]))
        # Extract the features
        features = rbm.weights
        rbms = np.resize(features, [features.shape[1], 100])
        Feature1 = w1 * autoenc
        Feature2 =  w2 * odcnn
        Feature3 =  w3 * rbms
        weighted_feature = Feature1 + Feature2 + Feature3
        learnper = round(weighted_feature .shape[0] * 0.75)
        train_data = weighted_feature [learnper:, :]
        train_target = Target[learnper:, :]
        test_data = weighted_feature [:learnper, :]
        test_target = Target[:learnper, :]
        Eval = Model_PROPOSED(train_data, train_target, test_data, test_target)
        Fitn[i] = (1 / Eval[4]) + Eval[8]
    return Fitn





