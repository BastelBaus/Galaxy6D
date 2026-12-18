from tkinter import Tk, Button
import tkinter as tk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

import MyLog
MyLog.setup_logging_queue() 


import asyncio

from InterfaceBLE import InterfaceBLE
from Model import Model


class App:

    def __init__(self):
        logger.debug('Initializing App')
        self.interface  = InterfaceBLE()
        self.model = Model(self.interface)
        self.window     = Window(self)

    async def exec(self):

        logger.debug('starting main app loop')
        while True:
            if self.interface.isConnected():
                logger.debug('draw')
                self.window.draw()
            await asyncio.sleep(1)


class Window(Tk):
    def __init__(self,app):
        logger.debug('Initializing TK window')
        self.app = app

        self.loop = asyncio.get_event_loop()
        super().__init__()
        self.title("Galexy6D Config Tool")

        #self.button = Button(text="My simple app.")
        #self.button.bind("<Button-1>", self.handle_button_press)
        #self.button.pack()

        plt.rcParams['figure.constrained_layout.use'] = True
        self.fig = plt.figure(figsize=(8, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().grid(row=0, column=1)
        
        #layout="constrained"
        ax = self.fig.subplots(4,2)
        self.ax_rate  = ax[0,0]
        self.ax_rate.set_ylabel('rate [LSB/s]')
        self.ax_ang   = ax[0,1]
        self.ax_ang.set_ylabel('angle  [LSB]')
        self.ax_acc   = ax[1,0]        
        self.ax_ang.set_ylabel('accel  [LSB]')
        
        self.ax_mag   = ax[0,1]
        self.ax_mag.set_ylabel('mag  [LSB/T]')
        self.ax_mag31  = ax[1,1]
        self.ax_mag31.set_xlabel('mag-x  [LSB/T]')
        self.ax_mag31.set_ylabel('mag-y  [LSB/T]')
        self.ax_mag32  = ax[2,1]
        self.ax_mag32.set_xlabel('mag-x  [LSB/T]')
        self.ax_mag32.set_ylabel('mag-z  [LSB/T]')
        self.ax_mag33  = ax[3,1]
        self.ax_mag33.set_xlabel('mag-y  [LSB/T]')
        self.ax_mag33.set_ylabel('mag-z  [LSB/T]')

        col = ['r','g','b']
        self.ax_rate_w = [None,None,None]
        for i in range(3): self.ax_rate_w[i], = self.ax_rate.plot([1,2,3],[1,0,4],col[i])

        self.ax_mag31_m = [None,None,None]
        self.ax_mag32_m = [None,None,None]
        self.ax_mag33_m = [None,None,None]
        for i in range(3): 
            self.ax_mag31_m[i], = self.ax_mag31.plot([1,2,3],[1,0,4],col[i])
            self.ax_mag32_m[i], = self.ax_mag32.plot([1,2,3],[1,0,4],col[i])
            self.ax_mag33_m[i], = self.ax_mag33.plot([1,2,3],[1,0,4],col[i])

            maxMag = 4000
            self.ax_mag31.set_xlim(-maxMag,maxMag)
            self.ax_mag31.set_ylim(-maxMag,maxMag)
            self.ax_mag32.set_xlim(-maxMag,maxMag)
            self.ax_mag32.set_ylim(-maxMag,maxMag)
            self.ax_mag33.set_xlim(-maxMag,maxMag)
            self.ax_mag33.set_ylim(-maxMag,maxMag)

            self.ax_mag31.set_xlabel('mag-x [LSB]')
            self.ax_mag31.set_ylabel('mag-y [LSB]')
            self.ax_mag32.set_xlabel('mag-x [LSB]')
            self.ax_mag32.set_ylabel('mag-z [LSB]')
            self.ax_mag33.set_xlabel('mag-y [LSB]')
            self.ax_mag33.set_ylabel('mag-z [LSB]')

        self.title("Create Widget")
        self.create_widgets()

    async def show(self):
        logger.info('starting show endless loop')
        while True:
            #self.label["text"] = self.animation
            #self.animation = self.animation[1:] + self.animation[0]
            self.update()
            await asyncio.sleep(.1)


    def draw(self):
        logger.debug('Plot data from BLE')

        logger.debug('- angular rates')
        data = self.app.model.getRates()
        xd = range(data.shape[0])
        #self.ax_rate.clear()
        for i in range(3):
            self.ax_rate_w[i].set_xdata(xd)
            self.ax_rate_w[i].set_ydata(data[:,i])
        self.ax_rate.set_xlim(np.min(xd),np.max(xd))
        self.ax_rate.set_ylim(np.min(data[:,:]),np.max(data[:,:]))



        logger.debug('- angles')
        data = self.app.model.getAngles()
        xd = range(data.shape[0])
        self.ax_ang.clear()
        self.ax_ang.plot(xd,data[:,0],'r')
        self.ax_ang.plot(xd,data[:,1],'g')
        self.ax_ang.plot(xd,data[:,2],'b')

        logger.debug('- accelerations')
        data = self.app.model.getAccelerations()
        xd = range(data.shape[0])
        self.ax_acc.clear()
        self.ax_acc.plot(xd,data[:,0],'r')
        self.ax_acc.plot(xd,data[:,1],'g')
        self.ax_acc.plot(xd,data[:,2],'b')


        # magnet fields
        logger.debug('- magnetic fields')
        data = self.app.model.getMagFields()
        xd = range(data.shape[0])
        
        # magnet time 
        self.ax_mag.clear()
        for i in range(9):
            self.ax_mag.plot(xd,data[:,i])
        
        logger.debug('- magnetic fields projections')
        # 3D plot mag fields projections
        for i in range(3): 
            self.ax_mag31_m[i].set_xdata(data[:,0+i*3])
            self.ax_mag31_m[i].set_ydata(data[:,1+i*3])
            self.ax_mag32_m[i].set_xdata(data[:,0+i*3])
            self.ax_mag32_m[i].set_ydata(data[:,2+i*3])
            self.ax_mag33_m[i].set_xdata(data[:,1+i*3])
            self.ax_mag33_m[i].set_ydata(data[:,2+i*3])

        logger.debug('- now refreshing')
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        self.canvas.draw_idle()
        
        logger.debug('- done')
        

    def btn_fnc(self):
        logger.debug("Button pushed")
        self.app.model.calcOffsets()

    def btn_save(self):
        logger.debug("save data")
        self.app.model.save()
        

    def create_widgets(self):

        
        #self.get_tk_widget().grid(row=0, column=0)
        logger.debug("Creating window 4")
        #plotbutton = tk.Button(self, text="do", command=lambda: self.auto_plot(ax))
        plotbutton = tk.Button(self, text="do",command=self.btn_fnc)
        plotbutton.grid(row=0, column=0)

        savebutton = tk.Button(self, text="save",command=self.btn_save)
        savebutton.grid(row=1, column=0)

        logger.debug("Creating window 5")

    def handle_button_press(self, event):
        self.destroy()

async def main():
    logger.debug("Logging: debug messages are on")
    logger.info( "Logging: info messages are on")

    app = App()
    
    logger.info("starting app")    
    appTask = asyncio.create_task(app.exec())
    pltTask = asyncio.create_task(app.window.show())
    conTask = asyncio.create_task(app.interface.connect())
    runTask = asyncio.create_task(app.interface.run())
        
    logger.info("all task started, waiting until they are finished")    
    await conTask
    await pltTask
    await runTask
    await appTask

    logger.info("all tasks finished, ending APP")

if __name__ == "__main__":
    asyncio.run( main() )
    #asyncio.run( App().exec() )