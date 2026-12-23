import sys, itertools; sys.path.insert(0,'/mnt/project-files/elektronik/magnetsim')
import magnetsim as ms
def cfg(dist, d, h, o='axial', fl=[1,1,-1], ang=(90,210,330), xy=7.0, piv=-17.0, zd=6, mR=22):
    return ms.merge(ms.DEFAULT,{"magnet":{"d":d,"h":h},"sensors":{"angles":list(ang),"R":20.8,"z":0},
      "magnets":{"angles":list(ang),"R":mR,"z":dist,"orient":o,"flip":fl},"pivot":[0,0,piv],
      "travel":{"xy":xy,"z_down":zd,"z_up":4.0,"tilt_deg":9.0,"twist_deg":10.0},"samples":300})
