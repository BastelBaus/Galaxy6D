
from InterfaceBLE import InterfaceBLE
import numpy as np
import pickle

import logging
logger = logging.getLogger(__name__)

class Model:

    def __init__(self,interface):
        self.interface = interface
        self.offsets = np.zeros( 17 )

    
    def getRates(self,offsetCalibrated=True):
         data = self.getData(offsetCalibrated)
         return data[:,1:4]

    def getAccelerations(self,offsetCalibrated=True):
         data = self.getData(offsetCalibrated)
         return data[:,4:7]

    def getAngles(self,offsetCalibrated=True):
         data = self.getData(offsetCalibrated)
         return np.cumsum(data[:,1:4],axis=0) #TODO: add the dt element to be a bit more precise

    def getMagFields(self):
        data = self.getData()
        return data[:,7:17]


    def save(self):
        logger.info('get data and save it to file')
        data = self.interface.getData()
        with open('data.pickle', 'wb') as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


    def calcOffsets(self):
        logger.info('get data and calculte offsets')
        data = self.interface.getData()
        self.offsets = np.mean(data,axis=0)
        logger.info(f'--> offsets are now {self.offsets.round(1)}')

    def getData(self,offsetCalibrated=True):
        data = self.interface.getData()
        if offsetCalibrated: return data - self.offsets
        else:                return data
        