# -*- coding: utf-8 -*-
"""
Created on Sun Oct 22 12:39:44 2023

@author:  BastelBaus
@Content: Script to plot and evaluate different magnet measurements 
          from a SimpleFull6DSPaceKnob device

Link: Magnetic Sensor Calibrataion Algorithms: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8401862/

"""

import logging 
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.DEBUG)

import csv
import numpy as np
import matplotlib.pyplot as plt

from Galaxy6DLib import Galaxy6D, MagneticSensor

#FILENAME = 'C:\\Users\\pagantroll\\Dokumente\\GitHub\\Simple6DSpaceKnob\\System\\data\\FullKnob_3D.csv'
#FILENAME = 'C:\\Users\\pagantroll\\Dokumente\\GitHub\\Simple6DSpaceKnob\\System\\data\\FullKnob_w_Top_3D.csv'
#FILENAME = 'C:\\Users\\pagantroll\\Dokumente\\01_Projekte\\03_BastelBaus\\14_Galaxy6D\\System\\data\\FullKnob_w_Top_3D_v2.csv'
#FILENAME = 'C:\\Users\\pagantroll\\Dokumente\\GitHub\\Galaxy6D\\System\\data\\simulated_data.csv'
plt.close('all')    

if False: # show reference testcase
    ms = MagneticSensor()
    ms.loadRaw(r'../Galaxy6DLib/tests/data/mag.txt')
    ms.calculateAll(targetField=0.54,method='minimize')
    ms.plot()
    plt.show(block=False)
    print('\n\n')
    ms.calculateAll(targetField=0.54,method='literature')
    ms.plot()
    plt.show(block=False)
    print('\n\n')
    
if False: # my own tests
    ms = [None,None,None]
    for i in range(3):
        ms[i] = MagneticSensor()
        ms[i].loadRaw(f'rawTest_{i}.txt')
        ms[i].calculateAll(targetField=0.54,method='minimize')
        #ms[i].plot()
        #plt.show(block=False)
        print('\n\n')

    ax = plt.figure().subplots(2,1)
    cor = [0 ,-20,-30]
    sgn = [1,1,-1]
    for i in  range(3):
        a = np.arctan2( ms[i].dataCal[0,:], ms[i].dataCal[1,:])*180/np.pi
        ax[0].plot(   np.mod(a -  i*120,360) ,label=f'{i}')
        a = np.arctan2( ms[i].dataCal[1,:], ms[i].dataCal[2,:])*180/np.pi
        ax[1].plot(   np.mod( sgn[i]*a + cor[i]  ,360) ,label=f'{i}' )
    plt.legend()

    plt.show(block=False)

if True: # my own tests

    g6d = Galaxy6D()
    g6d.loadFilePickle(r'./data/data_3D_long.pickle')

    g6d.estimateCalibration(0.54)
    for k in range(3): 
        #g6d.ms[k].calculateAll(0.54,method='minimizeVec')  
        g6d.ms[k].plot()
    g6d.doplot = True
    print("result: ", g6d.calRemainder() )

    ax = plt.figure().subplots(2,1)
    cor = [0 ,0,0]
    sgn = [1,1,1]
    for i in  range(3):
        a = np.arctan2( g6d.ms[i].dataCal[0,:], g6d.ms[i].dataCal[1,:])*180/np.pi
        ax[0].plot(   np.mod(a -  0*120,360) ,label=f'{i}')
        a = np.arctan2( g6d.ms[i].dataCal[1,:], g6d.ms[i].dataCal[2,:])*180/np.pi
        ax[1].plot(   np.mod( sgn[i]*a + cor[i]  ,360) ,label=f'{i}' )
    plt.legend()


        
plt.show()

if False:

    logger.info("start evaluation of measurement data")
    plt.close('all')
    
    g6d = Galaxy6D()
    g6d.loadFilePickle(r'../data/data_3D_long2.pickle')

    dt = np.mean(np.diff(g6d.ms[0].tm/1000))
    print(f'average dt={(dt*1000).round(1)}ms')

    for k in range(3): 
        g6d.ms[k].calculateAll(0.5)
        g6d.ms[k].plot()
        g6d.ms[k].saveRaw(f"rawTest_{k}.txt")
        
    plt.show()
    raise SystemExit
    #g6d.acc.calculateAll(0.5)
    #g6d.rate.calculateAll(0.5)
 
    rate =  g6d.rate.dataRaw.transpose() 
    time = g6d.rate.tm*dt
    n = rate.shape[0]
    
    mean1 = np.mean(rate[0:250,:],keepdims=True,axis=0)
    mean2 = np.mean(rate[4350:,:],keepdims=True,axis=0)    
    mean = np.mean(rate,keepdims=True,axis=0)
    print("RATE: Means \n",np.round(mean*1000)/1000,'\n',np.round(mean1*1000)/1000,'\n',np.round(mean2*1000)/1000)
    
    mean_dt = np.array([10,0.5,5])/4446
    
    #meanl = np.zeros((3,n))
    meanl = np.linspace(mean1[0]+mean_dt, mean2[0]+mean_dt, num=n)
    #meanl[0,:] = np.linspace(mean1[0], mean2[0], num=n)
    #meanl[:,1] = np.linspace(mean1[1], mean2[1], num=n)
    #meanl[:,2] = np.linspace(mean1[2], mean2[2], num=n)
    print("meanl:",meanl)
    print("rate:",rate)
    rate = rate-meanl
    
    
    data = np.concatenate( ( g6d.ms[0].dataRaw, g6d.ms[1].dataRaw, g6d.ms[2].dataRaw, g6d.ms[0].dataRaw*0+1))
    data = data[0:10,:]
    dataX = data.transpose()
    print(dataX.shape)

    dataXX = np.concatenate((dataX,np.arctan(dataX) ), axis=1) 
    dataXX = dataX

    angles = np.cumsum(rate,axis=0)*dt
    print(angles.shape)
    
    reg = np.linalg.lstsq(dataXX,angles,rcond=-1)[0]
    print("Regression:\n",reg)
     
    plt.figure();
    regData = np.matmul(dataXX,reg)
    
    plt.plot(regData,'-')
    plt.plot(angles,':')
    plt.title("estimated angles from magnet sensors (after lin regression)")
    plt.ylabel("angle [°]")
    plt.xlabel("samples @ 100Hz")
    plt.legend(["wx","wy","wz","wx_true","wy_true","wz_true"])
    plt.show()


    plt.figure();
    dataYY  = np.matmul( angles , np.linalg.pinv(np.asmatrix(reg)))
    plt.plot(dataYY)
    plt.plot(dataXX,':')
    
    plt.show()
     
    
 
    
    fig,ax = plt.subplots(3,sharex=True)
    for k in range(3): 
        sf6d.ms[k].calculateAll(0.5)
        sf6d.ms[k].plotTimeSignal(a1=ax[k])
