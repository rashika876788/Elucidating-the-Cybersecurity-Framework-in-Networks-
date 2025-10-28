import numpy as np
import cv2 as cv
import tflearn
from tensorflow.python.framework import ops
from tflearn.layers.conv import conv_2d, max_pool_2d
from tflearn.layers.core import input_data, dropout, fully_connected
from tflearn.layers.estimator import regression


def Model_1D_CNN(train_data, Y,sol):
    size = len(train_data)
    IMG_SIZE = 20
    train_data1 = np.zeros((len(train_data), IMG_SIZE, IMG_SIZE))
    for n in range(len(train_data)):
        train_data1[n, :, :] = cv.resize(train_data.shape[0], (IMG_SIZE, IMG_SIZE))
    X = np.reshape(train_data1, (len(train_data), IMG_SIZE, IMG_SIZE, 1))

    LR = 1e-3
    ops.reset_default_graph()
    convnet = input_data(shape=[None, 20, 20, 1], name='input')

    convnet = conv_2d(convnet, int(sol[3]), 5, name='layer-conv1', activation='linear')
    convnet = max_pool_2d(convnet, 5)

    convnet = conv_2d(convnet, 64, 5, name='layer-conv2', activation='linear')
    convnet = max_pool_2d(convnet, 5)

    convnet = conv_2d(convnet, 128, 5, name='layer-conv3', activation='linear')
    convnet = max_pool_2d(convnet, 5)

    convnet = conv_2d(convnet, 64, 5, name='layer-conv4', activation='linear')
    convnet = max_pool_2d(convnet, 5)

    convnet = conv_2d(convnet, 32, 5, name='layer-conv5', activation='linear')
    convnet = max_pool_2d(convnet, 5)

    convnet1 = fully_connected(convnet, 1024, name='layer-conv', activation='linear')
    convnet2 = dropout(convnet1, 0.8)

    convnet3 = fully_connected(convnet2, Y.shape[1], name='layer-conv-before-softmax', activation='linear')

    regress = regression(convnet3, optimizer='sgd', learning_rate=0.01,
                         loss='mean_square', name='target')

    model = tflearn.DNN(regress, tensorboard_dir='log')

    MODEL_NAME = 'test.model'.format(LR, '6conv-basic')
    model.fit({'input': X}, {'target': Y}, n_epoch=int(sol[4]),
              snapshot_step=500, show_metric=True, run_id=MODEL_NAME)

    Weights = model.get_weights(convnet3.W)
    Feature = cv.resize(Weights, (100, Y.shape[0]))
    return Feature
