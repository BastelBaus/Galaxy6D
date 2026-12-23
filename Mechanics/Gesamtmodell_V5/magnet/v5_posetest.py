import sys, json; sys.path.insert(0,'.'); from v5_magnet_cfg import cfg, ms
sys.path.insert(0,'/mnt/project-files/elektronik/magnetsim'); import posetest as pt
out={}
for name,dist,d,h,mR in (('V5_72mm',14.85,1.5,1,20),('V5_plus3mm',17.85,2,1.5,22)):
    c=cfg(dist,d,h,'tangential',ang=(350,90,190),piv=-14.3); c['magnets']['angles']=[90,210,330]; c['magnets']['R']=mR
    c['travel']['z_cal']=4.0
    e=ms.evaluate(c); print(name,e,flush=True)
    s=pt.run(c,f'/mnt/project-files/mechanik/v5/posetest_{name}')
    out[name]=dict(feld=e,achsen={k:s[k] for k in ('tx','ty','tz','rx','ry','rz')},gesamt=s['GESAMT'],
                   kombi_max_rms_fw=max(v['rms_firmware_pct'] for k,v in s.items() if '+' in k))
    print(json.dumps(out[name],ensure_ascii=False),flush=True)
json.dump(out,open('/mnt/project-files/mechanik/v5/posetest_V5.json','w'),indent=1,ensure_ascii=False)
