import matplotlib.pyplot as plt
import numpy as np
from prettytable import PrettyTable
import pandas as pd
import seaborn as sn
from itertools import cycle
from sklearn import metrics
from sklearn.metrics import roc_curve

def Plot_Results():
    species = ('RNN', 'LSTM', 'DNN', 'A-DTCN', 'FUGOA-MAD-DCN')
    epoch = [100, 200, 300, 400, 500]
    for a in range(5):
        Eval = np.load('Eval_all.npy', allow_pickle=True)[a]
        Terms = ['Accuracy', 'Recall', 'Specificity', 'Precision', 'FPR', 'FNR', 'FOR', 'TNR', 'NPV', 'FDR', 'F1-Score',
                 'MCC']
        Graph_Term = [0, 3, 9, 10, 11]
        Algorithm = ['TERMS', 'HHO-MAD-DCN', 'EOO-MAD-DCN', 'AOA-MAD-DCN', 'GOA-MAD-DCN', 'FUGOA-MAD-DCN']
        Classifier = ['TERMS', 'RNN', 'LSTM', 'DNN', 'A-DTCN', 'FUGOA-MAD-DCN']

        value = Eval[4, :, 4:]
        value[:, :-1] = value[:, :-1] * 100
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------Dataset_' + str(a + 1) +' Epochs(500) - Algorithm Comparison - ',
              '--------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('---------------------------------------------------Dataset_' + str(a + 1)  +' Epochs(500) - Classifier Comparison - ',
              '--------------------------------------------------')
        print(Table)

        Eval = np.load('Eval_all.npy', allow_pickle=True)[a]

        for j in range(len(Graph_Term)):
            Graph = np.zeros((Eval.shape[0], Eval.shape[1]))
            for k in range(Eval.shape[0]):
                for l in range(Eval.shape[1]):
                    if Graph_Term[j] == 9:
                        Graph[k, l] = Eval[k, l, Graph_Term[j] + 4]
                    else:
                        Graph[k, l] = Eval[k, l, Graph_Term[j] + 4] * 100

            # plt.plot(epoch, Graph[:, 0], color='r', linewidth=3, marker='*', markerfacecolor='blue', markersize=16,
            #          label="HHO-MAD-DCN")
            # plt.plot(epoch, Graph[:, 1], color='g', linewidth=3, marker='*', markerfacecolor='red', markersize=16,
            #          label="EOO-MAD-DCN")
            # plt.plot(epoch, Graph[:, 2], color='b', linewidth=3, marker='*', markerfacecolor='green', markersize=16,
            #          label="AOA-MAD-DCN")
            # plt.plot(epoch, Graph[:, 3], color='c', linewidth=3, marker='*', markerfacecolor='cyan', markersize=16,
            #          label="GOA-MAD-DCN")
            # plt.plot(epoch, Graph[:, 4], color='m', linewidth=3, marker='*', markerfacecolor='black', markersize=16,
            #          label="FUGOA-MAD-DCN")
            # plt.xlabel('Epochs')
            # plt.ylabel(Terms[Graph_Term[j]])
            # plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
            #            ncol=3, fancybox=True, shadow=True)
            # path1 = "./Results/Dataset_%s_%s_line_1.png" % (str(a + 1), Terms[Graph_Term[j]])
            # plt.savefig(path1)
            # plt.show()

        eval1 = np.load('Eval_all.npy', allow_pickle=True)[a]
        for j in range(len(Graph_Term)):
            Graph = np.zeros((eval1.shape[0], eval1.shape[1]))
            for k in range(eval1.shape[0]):
                for l in range(eval1.shape[1]):
                    if j == 9:
                        Graph[k, l] = eval1[ k, l, j + 4]
                    else:
                        Graph[k, l] = eval1[ k, l, j + 4] *100

            # data = [Graph[:, 0], Graph[:, 1], Graph[:, 2], Graph[:, 3], Graph[:, 4]]
            # labels = ['Epoch 50', 'Epoch 100', 'Epoch 150', 'Epoch 200', 'Epoch 250']
            # legend = ['DSO', 'EBOA', 'GMO', 'GOA', 'PROPOSED']
            # Colour = ['r', 'b', 'g', 'm', 'k']
            #
            # num_vars = len(labels)
            # angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)
            # angles = np.concatenate((angles, [angles[0]]))
            #
            # for i, d in enumerate(data):
            #     values = np.concatenate((d, [d[0]]))  # Close the polygon
            #     plt.plot(angles, values, marker='o', color=Colour[i], label=legend[i])
            #
            # for i, d in enumerate(data):
            #     values = np.concatenate((d, [d[0]]))  # Close the polygon
            #     plt.fill(angles, values, alpha=0.25)
            #
            # plt.xticks(angles[:-1], labels)
            # plt.ylabel(Terms[Graph_Term[j]])
            # plt.legend(loc='best')
            # path1 = "./New_results/Dataset_%s_EPOCH_LineGraph_%s_.png" % (m + 1, Terms[Graph_Term[j]])
            # plt.savefig(path1)
            # plt.show()

            X = np.asarray([4, 8, 12, 16, 20])
            plt.rcParams["figure.figsize"] = [7, 5]  # [8, 6]
            plt.rcParams["figure.autolayout"] = True
            width = 0.4
            fig, ax = plt.subplots()
            # Horizontal bar plot
            ax.barh(X, Graph[0, 5:10], width, color='#20f986', label='Epochs 100')
            ax.barh(X + width, Graph[1, 5:10], width, color='#ff08e8', label='Epochs 200')
            ax.barh(X + width + width, Graph[2, 5:10], width, color='#8ffe09', label='Epochs 300')
            ax.barh(X + width + width + width, Graph[3, 5:10], width, color='#730039', label='Epochs 400')
            ax.barh(X + width + width + width + width, Graph[4, 5:10], width, color='#ff073a',
                    label='Epochs 500')
            plt.yticks(X + 1, ('RNN', 'LSTM', 'DNN', 'A-DTCN', 'FUGOA-MAD-DCN'))
            plt.xlabel(Terms[Graph_Term[j]])
            # plt.xlim([75, 100])
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
            path1 = "./Results/Dataset_%s_Terms_%s_bar.png" % (str(a + 1), str(j + 1))
            plt.savefig(path1)
            plt.show()


def Confusion_matrix():
    # Confusion Matrix
    for a in range(5):
        Eval = np.load('Eval_all.npy', allow_pickle=True)[a]
        value = Eval[3, 4, :5]
        val = np.asarray([0, 1, 1])
        data = {'y_Actual': [val.ravel()],
                'y_Predicted': [np.asarray(val).ravel()]
                }
        df = pd.DataFrame(data, columns=['y_Actual', 'y_Predicted'])
        confusion_matrix = pd.crosstab(df['y_Actual'][0], df['y_Predicted'][0], rownames=['Actual'], colnames=['Predicted'])
        value = value.astype('int')

        confusion_matrix.values[0, 0] = value[1]
        confusion_matrix.values[0, 1] = value[3]
        confusion_matrix.values[1, 0] = value[2]
        confusion_matrix.values[1, 1] = value[0]

        sn.heatmap(confusion_matrix, annot=True).set(title='Accuracy = ' + str(Eval[3, 4, 4] * 100)[:5] + '%')
        sn.plotting_context()
        path1 = './Results/Confusion_%s.png' %(str(a+1))
        plt.savefig(path1)
        plt.show()

def Plot_ROC():
    lw = 2
    cls = ['RNN', 'LSTM', 'DNN', 'A-DTCN','FUGOA-MAD-DCN']
    colors1 = cycle(["plum", "red", "palegreen", "chocolate", "navy", ])
    colors2 = cycle(["hotpink", "plum", "chocolate", "navy", "red", "palegreen", "violet", "red"])
    for n in range(5):
        for i, color in zip(range(5), colors1):  # For all classifiers
            Predicted = np.load('roc_score.npy', allow_pickle=True)[n][i].astype('float')
            Actual = np.load('roc_act.npy', allow_pickle=True)[n][i].astype('int')
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual[:, -1], Predicted[:, -1].ravel())

            auc = metrics.roc_auc_score(Actual[:, -1], Predicted[:,
                                                       -1].ravel())

            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label="{0}".format(cls[i]),
            )

        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path1 = "./Results/_roc_%s.png"  %(str(n+1))
        plt.savefig(path1)
        plt.show()

def Plot_Fitness():

    for a in range(5):
        conv = np.load('Fitness.npy', allow_pickle=True)[a]
        ind = np.argsort(conv[:, conv.shape[1] - 1])
        x = conv[ind[0], :].copy()
        y = conv[4, :].copy()
        conv[4, :] = x
        conv[ind[0], :] = y

        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Algorithm = ['HHO-MAD-DCN', 'EOO-MAD-DCN', 'AOA-MAD-DCN', 'GOA-MAD-DCN', 'FUGOA-MAD-DCN']

        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        Table = PrettyTable()
        Table.add_column("ALGORITHMS", Statistics)
        for j in range(len(Algorithm)):
            Table.add_column(Algorithm[j], Value[j, :])
        print('--------------------------------------------------Dataset_'+str(a+1)+'Statistical Analysis--------------------------------------------------')
        print(Table)

        iteration = np.arange(conv.shape[1])
        plt.plot(iteration, conv[0, :], color='r', linewidth=3, marker='>', markerfacecolor='blue', markersize=8,
                 label="HHO-MAD-DCN")
        plt.plot(iteration, conv[1, :], color='g', linewidth=3, marker='>', markerfacecolor='red', markersize=8,
                 label="EOO-MAD-DCN")
        plt.plot(iteration, conv[2, :], color='b', linewidth=3, marker='>', markerfacecolor='green', markersize=8,
                 label="AOA-MAD-DCN")
        plt.plot(iteration, conv[3, :], color='m', linewidth=3, marker='>', markerfacecolor='yellow', markersize=8,
                 label="GOA-MAD-DCN")
        plt.plot(iteration, conv[4, :], color='k', linewidth=3, marker='>', markerfacecolor='cyan', markersize=8,
                 label="FUGOA-MAD-DCN")
        plt.xlabel('Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        path1 = "./Results/conv_%s.png"  %(str(a+1))
        plt.savefig(path1)
        plt.show()

def statistical_analysis(v):
    a = np.zeros((5))
    a[0] = np.min(v)
    a[1] = np.max(v)
    a[2] = np.mean(v)
    a[3] = np.median(v)
    a[4] = np.std(v)
    return a


if __name__ == "__main__":
    Plot_Results()
    # Confusion_matrix()
    # Plot_ROC()
    # Plot_Fitness()
