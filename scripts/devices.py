"""Numerically verify both discrete gfx1100 devices. Exclude integrated graphics."""
import json, os, platform
from pathlib import Path
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0,1")
import torch
import triton

def readhw(bus):
    root = Path(f"/sys/bus/pci/devices/0000:{bus:02x}:00.0/hwmon")
    return {p.name: int(p.read_text()) / 1000 for p in root.glob("hwmon*/temp*_input")}

def main():
    report = dict(os=platform.freedesktop_os_release()["PRETTY_NAME"], kernel=platform.release(),
                  torch=torch.__version__, hip=torch.version.hip, triton=triton.__version__, cards=[])
    assert torch.cuda.device_count() == 2 and torch.version.hip
    torch.manual_seed(2048)
    for i in range(2):
        dev = torch.device(f'cuda:{i}')
        p = torch.cuda.get_device_properties(dev)
        assert p.gcnArchName.split(':')[0] == 'gfx1100'
        r = dict(index=i, bus=p.pci_bus_id, arch=p.gcnArchName, vram=p.total_memory)
        for dtype in (torch.float32, torch.bfloat16):
            a = torch.randint(-4, 5, (1024, 1024)).to(dtype)
            b = torch.randint(-4, 5, (1024, 1024)).to(dtype)
            ref = (a.float() @ b.float()).to(dtype)
            c = a.to(dev) @ b.to(dev)
            torch.cuda.synchronize(dev)
            r[str(dtype)] = float((c.cpu().float()-ref.float()).abs().max())
            if dtype == torch.bfloat16:
                r["native_bf16_differences"] = int((c.cpu()!=ref).sum())
                torch.testing.assert_close(c.cpu(), ref, atol=0.0001, rtol=1/128)
                exact = (a.to(dev).float() @ b.to(dev).float()).bfloat16()
                torch.testing.assert_close(exact.cpu(), ref, atol=0, rtol=0)
            else:
                torch.testing.assert_close(c.cpu(), ref, atol=0, rtol=0)
        r['sensors_C'] = readhw(p.pci_bus_id)
        report['cards'].append(r)
    assert len({c['bus'] for c in report['cards']}) == 2
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
