
# https://www.dataleadsfuture.com/combining-traditional-thread-based-code-and-asyncio-in-python/



from bleak import BleakScanner
from bleak import BleakClient
from bleak import BleakGATTCharacteristic
from bleak import BleakError
#from concurrent.futures import ProcessPoolExecutor
import asyncio

import numpy as np

import time  
import struct

import logging
logger = logging.getLogger(__name__)
#logger.setLevel(logging.DEBUG)

class InterfaceBLE:
    ALIVE_UUID      = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
    SENSORDATA_UUID = "0627c3d7-fd46-45d6-b716-7755afeae35d"
    DEVNAME_UUID    = "00002a00-0000-1000-8000-00805f9b34fb"
    DEFAULT_KNOB_ADDRESS = "34:85:18:91:C0:3D" # 34:85:18:91:C0:3D

    DATA_SIZE = 5000
    data = np.zeros((DATA_SIZE,17)); # ==> [ie:i0] % DATA_SIZE is the data
    i0 = 0 # last free index
    i  = 0 # first used index 

    state = 0
    client = None
    
    STATE_NOT_CONNECTED =  0
    STATE_CONNECTED     =  1
    

    def __init__(self):
        self.device = None
        self.state  = InterfaceBLE.STATE_NOT_CONNECTED
    def getData(self) :
        first  = self.data[self.i0:,:]
        second = self.data[0:self.i0,:]
        linData = np.concatenate( (first,second) )
        maxI = np.min( [InterfaceBLE.DATA_SIZE, self.i] )
        return linData[(InterfaceBLE.DATA_SIZE-maxI):,:]

    def isConnected(self):
        return self.state == InterfaceBLE.STATE_CONNECTED
    
    def stop(self):
        self.state = 2 #TODO this dies not work

    async def run(self):
        await asyncio.sleep(1)
    
    def main(self):
        logger.info(f"Main Loop of __name__ started, endless reception to test")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.gather(self.connect()))

    def disconnected_callback(self,client):
        self.state = InterfaceBLE.STATE_NOT_CONNECTED
        logger.info("Disconnected callback called!")

    def process(self,bytes):        
        tm,wx,wy,wz,ax,ay,az,m0,m1,m2,m3,m4,m5,m6,m7,m8 = struct.unpack('<Q15h', bytes) 
         # i: signed int (4byte)
         # h: signed short (2 bytes)
         # Q: unsigend long (8bytes)
        
        self.data[self.i0, 0] = time.time()
        self.data[self.i0, 1] = wx; self.data[self.i0, 2] = wy; self.data[self.i0, 3] = wz
        self.data[self.i0, 4] = ax; self.data[self.i0, 5] = ay; self.data[self.i0, 6] = az
        self.data[self.i0, 7] = m0; self.data[self.i0, 8] = m1; self.data[self.i0, 9] = m2;
        self.data[self.i0,10] = m3; self.data[self.i0,11] = m4; self.data[self.i0,12] = m5;
        self.data[self.i0,13] = m6; self.data[self.i0,14] = m7; self.data[self.i0,15] = m8;
        self.data[self.i0,16] = tm

        self.i0 = self.i0 + 1 if self.i0 < (self.DATA_SIZE-1) else 0
        self.i = self.i + 1 

        if self.i0 % 40 == 0: logger.info(f" Rec Data: wx={wx} wy={wy} wz={wz}");

    def notify_callback(self,client: BleakGATTCharacteristic, data: bytearray):
        logger.debug(f"{client} ({len(data)}): {data}")
        self.process(data)

     
    async def _findGalaxy6D(self, address = DEFAULT_KNOB_ADDRESS, timeout=5.0):
        logger.info(f'searching for device at address {address}')
        self.device = await BleakScanner.find_device_by_address(address, timeout=timeout)
        if not self.device:
            logger.info(f"found no device at address={address} at timeout={timeout}")
            raise BleakError(f"A device with address {address} could not be found.")  
        #print(BleakScanner.discovered_devices_and_advertisement_data[address])
        logger.info(f"Found device {self.device.name} with address: {self.device.address} at RSSI= {self.device.rssi}")

    async def connect(self,address = DEFAULT_KNOB_ADDRESS):
            
        while True:
            try:
                await self._findGalaxy6D(address)
                break
            except BleakError:
                logger.info(f"Wait 0.2s and then try again")
                await asyncio.sleep(0.2)
                continue
                


        
        #try:
        if True:
            async with BleakClient(self.device, disconnected_callback=self.disconnected_callback,  winrt=dict(use_cached_services=False), timeout=2) as self.client:
                logger.info(f"Connected to {address}")
                self.state = InterfaceBLE.STATE_CONNECTED
                logger.info("Services:")
                for sno, service in enumerate(self.client.services):
                    logger.info(f" sno:{sno}, service:{service}")
                    for cno, char in enumerate(service.characteristics):
                        logger.info(f"  cno={cno} char: {char.properties}")

                logger.info("Install calbacks to receive data")
                await self.client.start_notify( self.SENSORDATA_UUID, self.notify_callback)
                #await self.client.start_notify( self.ALIVE_UUID, self.notify_callback )
                

                while self.state<2:
                    await asyncio.sleep(1.0); continue
                logger.info("Disconnected - ending")
        #except Bleak.TimeoutError:
        #    logger.info("Disconnected - ending")

        

if __name__ == "__main__":
    interface = InterfaceBLE()
    interface.main()
    print("BLE receiver client started successfull")
    