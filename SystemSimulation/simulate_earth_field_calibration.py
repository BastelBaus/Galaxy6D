# -*- coding: utf-8 -*-
"""
Created on Mon Oct  9 18:28:00 2023

@author:   BastelBaus
@content:  Script to simulate and evaluate the earth 
           magnetic field influence and calibration.
"""


import magpylib as magpy
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

# geometric parameters
z0         = 18      # [mm] distance between magnets and sensors
r_mag      = 17      # [mm] circle around which magnets are placed in 120° spacing
r_sen      = 14.5      # [mm] circle around which 3D sensors are placed in 120° spacing
mag_rot    = 60        # [°] rotation of magnets relative to sensors
mag_dia    = 5       # [mm] diameter of magnet
mag_thick  = 1.7      # mm
#mag_dia = 1.5       # [mm] diameter of magnet
#mag_thick = 0.5      # mm
# 5x1.7mm

# simulation parameters
n        = 400;     # number of points foir each segment
rot_span = 50;        # [°] full span of rotation
mov_span = 2;        # [mm] full span of linear movement 
#mag_str  = 1000;  
mag_str  = 1420;  #  NdFeB N48 (1,42 Tesla)

# properties of magnetic sensor
mag_noise  = 0.0001  # [mT] 
mag_sens_low  =  3000 # [LSB/G] Sensitivity of magnetometer
mag_sens_high = 12000 # [LSB/G] Sensitivity of magnetometer
mag_sens = mag_sens_high 
mag_sens_mT = mag_sens/10 # [LSB/mT] convert GAUSS to TEslas: 1G = 10-4T ==> 1G = 10mT

# flags to configure simulation
show_animation    = True
show_fit_result   = True
show_setup        = True
show_measurements = True



# Define a custom field function
def earth_field_func(field, observers):
    observers = np.asarray(observers)
    earth_mag = 0.048783  # for earth magnetic field in mT
    # by default points in x-direction
    return np.repeat([[earth_mag, 0, 0]], len(observers), axis=0)


#sqrt(1.21230326^2 1.13815976^2 + 0.85466642^2)

#b  = [-0.11891652  0.00977355  0.00958898]  GAUSS
#Ai = [[ 1.21230326 -0.07574217 -0.00889082]
# [-0.07574217  1.13815976 -0.01706751]
# [-0.00889082 -0.01706751  0.85466642]]  GAUSS / GAUSS


def main():
    
    plt.close('all')
    # Create a Cuboid magnet with magnetic polarization
    # of 1000 mT pointing in x-direction and sides of
    # 1,2 and 3 mm respectively.    
    #cube = magpy.magnet.Cuboid(magnetization=(1000,0,0), dimension=(1,2,6))    
    #ts = np.linspace(0, 60, 60)
    #pos = np.array([(40, 40, np.sin(2*np.pi*t/30)*4) for t in ts])    
    #pos = np.array([(np.sin(2*np.pi*t/30)*4, np.cos(2*np.pi*t/30)*4, 0) for t in ts])

    
    
    # the default positions of the magnets 
    pos1 = (np.sin(np.deg2rad(   0))*r_mag, np.cos(np.deg2rad(   0))*r_mag, 0)
    pos2 = (np.sin(np.deg2rad( 120))*r_mag, np.cos(np.deg2rad( 120))*r_mag, 0)
    pos3 = (np.sin(np.deg2rad(-120))*r_mag, np.cos(np.deg2rad(-120))*r_mag, 0)
    ori1 = R.from_rotvec((0, 0, 0))
    ori2 = R.from_rotvec((0.5*np.pi, 0, 0))
    ori3 = R.from_rotvec((0, 0.5*np.pi, 0))
    #ori1 = ori2; ori3 = ori1
    #ori2 = ori1; ori3 = ori1
    mag_size     = (mag_dia,mag_thick) 
    mag_strength = (0,0,mag_str)
    

    # Create custom source
    earth_field = magpy.misc.CustomSource(
        field_func=earth_field_func,
        style_label="Earth magnetic field",
    )
    
    # Usage for earth field in x
    #earth_field.getB([1, 2, 3]) # for an observer
    # -> array([0.05, 0.  , 0.  ]) 
    
    # Usage for earth field in y
    #earth_field.rotate_from_angax(90, "z")
    #earth_field.getB([[1, 2, 3],[4,5,6]]).round(6)
    # -> array([[-0.  , -0.05,  0.  ],
    #           [-0.  , -0.05,  0.  ]])
    
    
    cube1 = magpy.magnet.Cylinder(magnetization=mag_strength, dimension=mag_size, position=pos1, orientation=ori1 )
    cube2 = magpy.magnet.Cylinder(magnetization=mag_strength, dimension=mag_size, position=pos2, orientation=ori2 )
    cube3 = magpy.magnet.Cylinder(magnetization=mag_strength, dimension=mag_size, position=pos3, orientation=ori3 )
    cube1.rotate_from_angax(mag_rot, "z", anchor=0, start=0)
    cube2.rotate_from_angax(mag_rot, "z", anchor=0, start=0)
    cube3.rotate_from_angax(mag_rot, "z", anchor=0, start=0)
    cubes = magpy.Collection(cube1,cube2,cube3)    
    #cubes = magpy.Collection(cube2)  
    #cubes = magpy.Collection(earth_field)  
    
    
    # Create a Sensor for measuring the field
    pos1 = (np.sin(np.deg2rad(   0))*r_sen, np.cos(np.deg2rad(   0))*r_sen, -z0)
    pos2 = (np.sin(np.deg2rad( 120))*r_sen, np.cos(np.deg2rad( 120))*r_sen, -z0)
    pos3 = (np.sin(np.deg2rad(-120))*r_sen, np.cos(np.deg2rad(-120))*r_sen, -z0)
    
    sensor1 = magpy.Sensor(position=pos1)
    sensor2 = magpy.Sensor(position=pos2)
    sensor3 = magpy.Sensor(position=pos3)    
    sensor3.rotate_from_angax(angle=   0, axis='z') # vectors perpendicular to center
    sensor2.rotate_from_angax(angle=-120, axis='z') # vectors perpendicular to center
    sensor1.rotate_from_angax(angle=+120, axis='z') # vectors perpendicular to center
    sensors = magpy.Collection(sensor1,sensor2,sensor3)

    
    

    # vectrors for rotation, movement and nothing
    r = np.linspace(-rot_span, rot_span, n); # rotation vector r
    m = np.linspace(-mov_span , mov_span , n); # movement vector m
    z = np.zeros(n); # zero vector z
    
    # rotations in each axis
    rot1 = np.concatenate((r,z,z,z,z,z));
    rot2 = np.concatenate((z,r,z,z,z,z));
    rot3 = np.concatenate((z,z,r,z,z,z));
    
    rot1 = np.cumsum( np.random.rand(n*6,1)*5000 + 0.001 )/4/100*0
    rot2 = np.cumsum( np.random.rand(n*6,1)*5000 + 0.00001 )/4/100*0
    rot3 = np.cumsum( np.random.rand(n*6,1)*5000 + 0.00001 )/4/100*0
    
    rot  = np.transpose( np.concatenate([[rot1],[rot2],[rot3]]));
    
    sensors.rotate_from_angax(rot1, "x", anchor=0, start=0)
    sensors.rotate_from_angax(rot2, "y", anchor=0, start=0)
    sensors.rotate_from_angax(rot3, "z", anchor=0, start=0)
    
    # movements in each direction
    mov1 = np.concatenate((z,z,z,m,z,z));
    mov2 = np.concatenate((z,z,z,z,m,z));
    mov3 = np.concatenate((z,z,z,z,z,m));
    mov = np.transpose([mov1, mov2 ,mov3])
    #cubes.move(mov, start=0)

    # the matrix of displacemenbt of the knob in all 6 dimensions
    displacement = np.concatenate([rot,mov],axis=1)
       

    SFE    = 0
    OFFSET = 0
    NOISE  = 0.001


    OFFSET = list(np.random.randn(9)/100)
    OFFSET = np.diag(OFFSET)
    SFE    = list((np.random.randn(9)/10-0.2))
    SFE   =  np.random.randn(9,9)/100 + np.diag(SFE) + np.diag(list(np.ones(9)))
    print(np.round(OFFSET*100)/10)
    print(np.round(SFE*100)/100)
    # measrured B field and transformed with arctan
    Bm = magpy.getB(cubes, sensors).reshape(6*n,9);
    Bm =  np.matmul(Bm,SFE) +  \
            np.random.randn(6*n,9)*NOISE +   \
            np.matmul(np.ones((6*n,9)),OFFSET) 
                
    Bm = np.round(Bm*mag_sens)/mag_sens; # resolution    
    Bx = np.arctan(Bm);
    Bx = np.arccos(Bm);    
    By = np.arcsin(Bm);
    #B  = np.concatenate([Bm,Bx,By],axis=1)
    B  = Bm
    #B = Bm
  
  
    FOLDER = 'data'
    
    if 1==0:
        filename = FOLDER + "/simulated_data.csv"
        with open(filename, "w") as text_file:
            for k in range(Bm.shape[0]):
                print("Timestamp,0",file=text_file, end="")
                for m in range(9):
                    print(f",{np.round(Bm[k][m]*10*3000)}",file=text_file, end="")
                print(",",file=text_file)
    
    #import evaluate_measurements
    #evaluate_measurements.main()
    
    if show_measurements:
        for i in range(9):
            plt.plot(Bm[:,i]*10)
        plt.title('Raw measurements')
        plt.ylabel('field [GAUSS]');
        plt.show(block=False);
    
        for i in range(9):
            plt.plot((Bm[:,i]-np.mean(Bm[:,i]))*10)
        plt.title('Raw measurements')
        plt.ylabel('field [GAUSS]');
        plt.show(block=False);
            
    if show_setup:
        fig = plt.figure()
        magpy.show(cubes, sensors, canvas=fig, backend='matplotlib',block=False)
        plt.show();
        #plt.show(block=False);
        #magpy.show(cubes, sensors, backend='matplotlib',block=False)
        for ii in range(0,360,1):
            plt.gca().view_init(elev=10., azim=ii)
            plt.savefig(f"{FOLDER}/movie{ii:03}.png")
            print(f"saved {ii}")

  
    return

    # regress and estimate
    reg = np.linalg.lstsq(B,displacement)[0]
    with np.printoptions(precision=0, suppress=True):
        print(reg)
    estimated = np.matmul(B,reg)    
    rms = np.sqrt(np.mean(np.square(estimated-displacement)));
    #np.set_printoptions(formatter={'float': "\t{: 5.1f}\t".format})
    #print(reg)
    #print(rms)
    
    # show results



    if show_fit_result:
        plt.subplot(2,1,1)
        for i in range(6): plt.plot(estimated[:,i])
        plt.title('Least Square Fit Results')
        plt.ylabel('estim. displ.[°] and [mm]');
        plt.subplot(2,1,2)
        for i in range(6): plt.plot(displacement[:,i])
        plt.ylabel('real displ.[°] and [mm]');plt.xlabel('simulation step')
        plt.show()
        
    
    return
    if show_animation:
        with magpy.show_context(cubes, sensors, animation=True, backend='matplotlib'):
            magpy.show(col=1)
            magpy.show(output='Bx',col=2, style_legend_show=False )
            magpy.show(output='By',col=3, style_legend_show=False )
            magpy.show(output='Bz',col=4, style_legend_show=False )
    
    
    return rms;

if __name__ == '__main__':

    print(main())
    
