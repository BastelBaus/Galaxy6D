
import pickle
import matplotlib.pyplot as plt
import numpy as np

with open('data.pickle', 'rb') as handle:
    data = pickle.load(handle)

plt.close('all')

ax = plt.figure().subplots(4,2)

ofs = np.asarray( [ -1300,1500, 800, 
                      500,1500,-500 , 
                      800,1500,1000] )

#ax[0,0].plot(data[:,1:4])    
#ax[0,1].plot(data[:,7:16])    

for i in range(9):
    data[:, 7+i] = data[:, 7+i] - ofs[i]


ax[1,1].plot(data[:, 7],data[:, 8],'r')    
ax[2,1].plot(data[:, 7],data[:, 9],'r')    
ax[3,1].plot(data[:, 8],data[:, 9],'r',label='sensor_1')    
ax[1,1].plot(data[:,10],data[:,11],'g')    
ax[2,1].plot(data[:,10],data[:,12],'g')    
ax[3,1].plot(data[:,11],data[:,12],'g',label='sensor_2')    
ax[1,1].plot(data[:,13],data[:,14],'b')    
ax[2,1].plot(data[:,13],data[:,15],'b')    
ax[3,1].plot(data[:,14],data[:,15],'b',label='sensor_3')    
ax[3,1].legend()

# absolute earth magnbetic field
ax[0,0].plot(np.sqrt(np.mean(np.square( data[:, 7:10] ),axis=1)),'r')    
ax[0,0].plot(np.sqrt(np.mean(np.square( data[:,10:13] ),axis=1)),'g')    
ax[0,0].plot(np.sqrt(np.mean(np.square( data[:,13:16] ),axis=1)),'b')    
ax[0,0].set_ylabel('abs')



# angles
ax[1,0].plot(np.arctan2(data[:, 7],data[:, 8])*180/np.pi,'r')    
ax[2,0].plot(np.arctan2(data[:, 7],data[:, 9])*180/np.pi,'r')    
ax[3,0].plot(np.arctan2(data[:, 8],data[:, 9])*180/np.pi+0,'r',label='sensor_1')    
ax[1,0].plot(np.arctan2(data[:,10],data[:,11])*180/np.pi,'g')    
ax[2,0].plot(np.arctan2(data[:,10],data[:,12])*180/np.pi,'g')    
ax[3,0].plot(np.arctan2(data[:,11],data[:,12])*180/np.pi+0,'g',label='sensor_2')    
ax[1,0].plot(np.arctan2(data[:,13],data[:,14])*180/np.pi,'b')    
ax[2,0].plot(np.arctan2(data[:,13],data[:,15])*180/np.pi,'b')    
ax[3,0].plot(np.arctan2(data[:,14],data[:,15])*180/np.pi+0,'b',label='sensor_3')    




ax[1,0].set_ylabel('x/y angle [°]')
ax[2,0].set_ylabel('x/z angle [°]')
ax[3,0].set_ylabel('y/z angle [°]')

dt = np.mean(np.diff( data[:,0]) )
print("dt: ",dt)
raise SystemExit
            

# import library
from nonlinear_estimation_toolbox.filters.ekf import EKF
from nonlinear_estimation_toolbox.distributions import Gaussian
from nonlinear_estimation_toolbox.system_models import AdditiveNoiseSystemModel
from nonlinear_estimation_toolbox.measurement_models import AdditiveNoiseMeasurementModel, MeasurementModel
from nonlinear_estimation_toolbox.utils import ColumnVectors
import numpy as np

# create a filter
filter = EKF()

# define system model
class SquareSysModel(AdditiveNoiseSystemModel):
    def system_equation(self, state_samples: ColumnVectors) -> ColumnVectors:
        a,b,c,ap,bp,cp,ao,bo,co = state_samples
        pred = np.stack([a + ap*dt, b + bp*dt, c + cp*dt, ap, bp, cp,ao,bo,co])

        return pred 

# define measurement model
class CubicMeasModel(AdditiveNoiseMeasurementModel):
    def measurement_equation(self, state_samples: ColumnVectors) -> ColumnVectors:
        a,b,c,ap,bp,cp,ao,bo,co = state_samples
        
        return np.stack( [ap+ao, bp+bo, cp+co] )

# set the initial state
initial_state = Gaussian(ColumnVectors([0,0,0,0,0,0,0,0,0])*10000, np.eye(9)*5)
filter.set_state(initial_state)

# instantiate system model and noise
sys_model = SquareSysModel()
sys_noise = Gaussian(ColumnVectors([0,0,0,0,0,0,0,0,0]), np.eye(9)*5)
sys_model.set_noise(sys_noise)

# instantiate measurement model and noise
meas_model = CubicMeasModel()
meas_noise = Gaussian(ColumnVectors([0,0,0]), np.eye(3))
meas_model.set_noise(meas_noise)
measurement = ColumnVectors([0,0,0])

n = data.shape[0]
kfdata = np.zeros((n,6))

for i in range(n):
    # prediction step
    filter.predict(sys_model)
    #print(filter.get_state())

    # measurement update step
    meas = ColumnVectors( data[i,1:4] )
    filter.update(meas_model, meas )
    # print(filter.get_state())
    #print("Mean:",filter.get_state().mean[3:6])
    tmp =  filter.get_state().mean[0:6]
    kfdata[i,:] = tmp.T
    
ax[3,0].plot(kfdata[:,0:3])    
ax[3,0].plot(np.cumsum(data[:,1:4],axis=0)*dt,':')      
plt.show()
    


