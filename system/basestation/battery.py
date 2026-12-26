"""Explicit simulated energy budget; never presented as hardware telemetry."""
class SimBattery:
    capacity_wh = 240.0
    reserve_percent = 20.0

    def __init__(self):
        self.energy_wh=self.capacity_wh
        self.charging=False

    @property
    def percent(self):return round(100*self.energy_wh/self.capacity_wh,1)

    def step(self,dt,speed,climb=0.,charging=False):
        self.charging=bool(charging)
        watts=-120. if charging else 24.+60.*abs(speed)**2+max(0.,climb)*18.*9.81/.55
        self.energy_wh=max(0.,min(self.capacity_wh,self.energy_wh-watts*max(0.,dt)/3600.))

    def public(self):
        return dict(percent=self.percent,source='simulated',charging=self.charging,
                    capacityWh=self.capacity_wh,reservePercent=self.reserve_percent)
